// SPDX-License-Identifier: Apache-2.0
// made by doors-make from kernels/state/doors.def. Do not change it here.
#![allow(clippy::too_many_arguments)]

use crate::parts::*;

/// The library of this kind, opened and fitting.
pub struct State {
    why: Why,
    ready: unsafe extern "C" fn(Handle) -> i32,
    expand: unsafe extern "C" fn(*const RawExpand, Handle) -> i32,
    mix: unsafe extern "C" fn(*const RawMix, Handle) -> i32,
    inject: unsafe extern "C" fn(*const RawInject, Handle) -> i32,
    lexical: unsafe extern "C" fn(*const RawLexical, Handle) -> i32,
    delta: unsafe extern "C" fn(*const RawDelta, Handle) -> i32,
    add_mix: unsafe extern "C" fn(*const RawAddMix, Handle) -> i32,
    triple: unsafe extern "C" fn(*const RawTriple, Handle) -> i32,
    read_three: unsafe extern "C" fn(*const RawReadThree, Handle) -> i32,
    write_three: unsafe extern "C" fn(*const RawWriteThree, Handle) -> i32,
    nano_read_latent: unsafe extern "C" fn(*const RawNanoReadLatent, Handle) -> i32,
    nano_read_own: unsafe extern "C" fn(*const RawNanoReadOwn, Handle) -> i32,
    nano_between: unsafe extern "C" fn(*const RawNanoBetween, Handle) -> i32,
    nano_words: unsafe extern "C" fn(*const RawNanoWords, Handle) -> i32,
    nano_final: unsafe extern "C" fn(*const RawNanoFinal, Handle) -> i32,
    nano_read_share: unsafe extern "C" fn(*const RawNanoReadShare, Handle) -> i32,
    nano_read_up: unsafe extern "C" fn(*const RawNanoReadUp, Handle) -> i32,
    nano_read_rows: unsafe extern "C" fn(*const RawNanoReadRows, Handle) -> i32,
    nano_read_wide: unsafe extern "C" fn(*const RawNanoReadWide, Handle) -> i32,
    nano_read: unsafe extern "C" fn(*const RawNanoRead, Handle) -> i32,
    gdp: unsafe extern "C" fn(*const RawGdp, Handle) -> i32,
    seed: unsafe extern "C" fn(*const RawSeed, Handle) -> i32,
    seed_stamp: unsafe extern "C" fn(*const RawSeedStamp, Handle) -> i32,
    seed_stamp_many: unsafe extern "C" fn(*const RawSeedStampMany, Handle) -> i32,
    engram: unsafe extern "C" fn(*const RawEngram, Handle) -> i32,
    engram_rows: unsafe extern "C" fn(*const RawEngramRows, Handle) -> i32,
    engram_gate: unsafe extern "C" fn(*const RawEngramGate, Handle) -> i32,
    engram_rows8: unsafe extern "C" fn(*const RawEngramRows8, Handle) -> i32,
    engram_gate8: unsafe extern "C" fn(*const RawEngramGate8, Handle) -> i32,
    sinkhorn: unsafe extern "C" fn(*const RawSinkhorn, Handle) -> i32,
    transport: unsafe extern "C" fn(*const RawTransport, Handle) -> i32,
    tap: unsafe extern "C" fn(*const RawTap, Handle) -> i32,
    delta_project: unsafe extern "C" fn(*const RawDeltaProject, Handle) -> i32,
    delta_part: unsafe extern "C" fn(*const RawDeltaPart, Handle) -> i32,
    qwen_mix: unsafe extern "C" fn(*const RawQwenMix, Handle) -> i32,
    qwen_mixer: unsafe extern "C" fn(*const RawQwenMixer, Handle) -> i32,
    qwen_delta: unsafe extern "C" fn(*const RawQwenDelta, Handle) -> i32,
    qwen_features: unsafe extern "C" fn(*const RawQwenFeatures, Handle) -> i32,
    qwen_lexed: unsafe extern "C" fn(*const RawQwenLexed, Handle) -> i32,
    qwen_settle: unsafe extern "C" fn(*const RawQwenSettle, Handle) -> i32,
    qwen_mixer_one: unsafe extern "C" fn(*const RawQwenMixerOne, Handle) -> i32,
    qwen_mixer_twelve_one: unsafe extern "C" fn(*const RawQwenMixerTwelveOne, Handle) -> i32,
    qwen_delta_one: unsafe extern "C" fn(*const RawQwenDeltaOne, Handle) -> i32,
    qwen_delta_twelve_one: unsafe extern "C" fn(*const RawQwenDeltaTwelveOne, Handle) -> i32,
    qwen_delta_wide_twelve_one: unsafe extern "C" fn(*const RawQwenDeltaWideTwelveOne, Handle) -> i32,
    qwen_open_twelve: unsafe extern "C" fn(*const RawQwenOpenTwelve, Handle) -> i32,
    qwen_settle_one: unsafe extern "C" fn(*const RawQwenSettleOne, Handle) -> i32,
    qwen_features_one: unsafe extern "C" fn(*const RawQwenFeaturesOne, Handle) -> i32,
    qwen_lexed_one: unsafe extern "C" fn(*const RawQwenLexedOne, Handle) -> i32,
    qwen_lexical: unsafe extern "C" fn(*const RawQwenLexical, Handle) -> i32,
    flash_read_rows: unsafe extern "C" fn(*const RawFlashReadRows, Handle) -> i32,
    flash_read_gate: unsafe extern "C" fn(*const RawFlashReadGate, Handle) -> i32,
    flash_read_fold: unsafe extern "C" fn(*const RawFlashReadFold, Handle) -> i32,
    flash_read_update: unsafe extern "C" fn(*const RawFlashReadUpdate, Handle) -> i32,
    flash_read_mix: unsafe extern "C" fn(*const RawFlashReadMix, Handle) -> i32,
    flash_read_post: unsafe extern "C" fn(*const RawFlashReadPost, Handle) -> i32,
    flash_read_write: unsafe extern "C" fn(*const RawFlashReadWrite, Handle) -> i32,
    flash_read_tap: unsafe extern "C" fn(*const RawFlashReadTap, Handle) -> i32,
    qwen_long_delta: unsafe extern "C" fn(*const RawQwenLongDelta, Handle) -> i32,
    qwen_long_lexical: unsafe extern "C" fn(*const RawQwenLongLexical, Handle) -> i32,
    m8: unsafe extern "C" fn(*const RawM8, Handle) -> i32,
    add_m8: unsafe extern "C" fn(*const RawAddM8, Handle) -> i32,
    qwen_m8: unsafe extern "C" fn(*const RawQwenM8, Handle) -> i32,
    qwen_turn_delta: unsafe extern "C" fn(*const RawQwenTurnDelta, Handle) -> i32,
    qwen_turn_lexical: unsafe extern "C" fn(*const RawQwenTurnLexical, Handle) -> i32,
    qwen_block_delta: unsafe extern "C" fn(*const RawQwenBlockDelta, Handle) -> i32,
    qwen_block_delta_one: unsafe extern "C" fn(*const RawQwenBlockDeltaOne, Handle) -> i32,
    qwen_block_inner: unsafe extern "C" fn(*const RawQwenBlockInner, Handle) -> i32,
    qwen_gather: unsafe extern "C" fn(*const RawQwenGather, Handle) -> i32,
    qwen_ngram: unsafe extern "C" fn(*const RawQwenNgram, Handle) -> i32,
    qwen_convolve: unsafe extern "C" fn(*const RawQwenConvolve, Handle) -> i32,
}

impl State {
    pub(crate) fn open(folder: &Path) -> Done<Self> {
        let library = Library::own(&file(folder, "state")?)?;
        // SAFETY: every library of ours has these entries with these signatures; the fingerprint covers all others.
        unsafe {
            fits("state", library.entry::<unsafe extern "C" fn() -> u64>("state_doors")?(), 0xea1f4a22b0fcb532)?;
            Ok(Self {
                why: library.entry("state_why")?,
                ready: library.entry("state_open")?,
                expand: library.entry("state_expand")?,
                mix: library.entry("state_mix")?,
                inject: library.entry("state_inject")?,
                lexical: library.entry("state_lexical")?,
                delta: library.entry("state_delta")?,
                add_mix: library.entry("state_add_mix")?,
                triple: library.entry("state_triple")?,
                read_three: library.entry("state_read_three")?,
                write_three: library.entry("state_write_three")?,
                nano_read_latent: library.entry("state_nano_read_latent")?,
                nano_read_own: library.entry("state_nano_read_own")?,
                nano_between: library.entry("state_nano_between")?,
                nano_words: library.entry("state_nano_words")?,
                nano_final: library.entry("state_nano_final")?,
                nano_read_share: library.entry("state_nano_read_share")?,
                nano_read_up: library.entry("state_nano_read_up")?,
                nano_read_rows: library.entry("state_nano_read_rows")?,
                nano_read_wide: library.entry("state_nano_read_wide")?,
                nano_read: library.entry("state_nano_read")?,
                gdp: library.entry("state_gdp")?,
                seed: library.entry("state_seed")?,
                seed_stamp: library.entry("state_seed_stamp")?,
                seed_stamp_many: library.entry("state_seed_stamp_many")?,
                engram: library.entry("state_engram")?,
                engram_rows: library.entry("state_engram_rows")?,
                engram_gate: library.entry("state_engram_gate")?,
                engram_rows8: library.entry("state_engram_rows8")?,
                engram_gate8: library.entry("state_engram_gate8")?,
                sinkhorn: library.entry("state_sinkhorn")?,
                transport: library.entry("state_transport")?,
                tap: library.entry("state_tap")?,
                delta_project: library.entry("state_delta_project")?,
                delta_part: library.entry("state_delta_part")?,
                qwen_mix: library.entry("state_qwen_mix")?,
                qwen_mixer: library.entry("state_qwen_mixer")?,
                qwen_delta: library.entry("state_qwen_delta")?,
                qwen_features: library.entry("state_qwen_features")?,
                qwen_lexed: library.entry("state_qwen_lexed")?,
                qwen_settle: library.entry("state_qwen_settle")?,
                qwen_mixer_one: library.entry("state_qwen_mixer_one")?,
                qwen_mixer_twelve_one: library.entry("state_qwen_mixer_twelve_one")?,
                qwen_delta_one: library.entry("state_qwen_delta_one")?,
                qwen_delta_twelve_one: library.entry("state_qwen_delta_twelve_one")?,
                qwen_delta_wide_twelve_one: library.entry("state_qwen_delta_wide_twelve_one")?,
                qwen_open_twelve: library.entry("state_qwen_open_twelve")?,
                qwen_settle_one: library.entry("state_qwen_settle_one")?,
                qwen_features_one: library.entry("state_qwen_features_one")?,
                qwen_lexed_one: library.entry("state_qwen_lexed_one")?,
                qwen_lexical: library.entry("state_qwen_lexical")?,
                flash_read_rows: library.entry("state_flash_read_rows")?,
                flash_read_gate: library.entry("state_flash_read_gate")?,
                flash_read_fold: library.entry("state_flash_read_fold")?,
                flash_read_update: library.entry("state_flash_read_update")?,
                flash_read_mix: library.entry("state_flash_read_mix")?,
                flash_read_post: library.entry("state_flash_read_post")?,
                flash_read_write: library.entry("state_flash_read_write")?,
                flash_read_tap: library.entry("state_flash_read_tap")?,
                qwen_long_delta: library.entry("state_qwen_long_delta")?,
                qwen_long_lexical: library.entry("state_qwen_long_lexical")?,
                m8: library.entry("state_m8")?,
                add_m8: library.entry("state_add_m8")?,
                qwen_m8: library.entry("state_qwen_m8")?,
                qwen_turn_delta: library.entry("state_qwen_turn_delta")?,
                qwen_turn_lexical: library.entry("state_qwen_turn_lexical")?,
                qwen_block_delta: library.entry("state_qwen_block_delta")?,
                qwen_block_delta_one: library.entry("state_qwen_block_delta_one")?,
                qwen_block_inner: library.entry("state_qwen_block_inner")?,
                qwen_gather: library.entry("state_qwen_gather")?,
                qwen_ngram: library.entry("state_qwen_ngram")?,
                qwen_convolve: library.entry("state_qwen_convolve")?,
            })
        }
    }

    /// Makes ready on this card what must be ready before anything waits.
    pub(crate) fn prepare(&self, queue: Handle) -> Done {
        // SAFETY: as above.
        unsafe { answer("state_open", (self.ready)(queue), self.why) }
    }
}

/// Copy each embedding to each of four residual streams
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Expand {
    /// 1..=4096
    pub rows: i32,
    /// read: i32 [rows], at a multiple of 4. -1 means a zero embedding for warmup
    pub words: Spot,
    /// read: half [248320][2048], at a multiple of 16
    pub table: Spot,
    /// written: f32 [rows][4][2048], at a multiple of 4
    pub wide: Spot,
}

#[repr(C)]
pub(crate) struct RawExpand {
    rows: i32,
    words: u64,
    table: u64,
    wide: u64,
}
const _: () = assert!(size_of::<RawExpand>() == 32 && std::mem::offset_of!(RawExpand, wide) == 24);

impl Expand {
    pub const NAME: &'static str = "state_expand";

    /// So many bytes `words` has; none if the numbers make no size.
    pub fn words_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `table` has; none if the numbers make no size.
    pub fn table_bytes() -> Option<u64> {
        bytes(16, &[whole(248320), whole(2048)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(2048)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4096)?;
        self.words.takes("words", Self::words_bytes(self.rows), 4)?;
        self.table.takes("table", Self::table_bytes(), 16)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "words", self.words.first(Self::words_bytes(self.rows))),
            (Use::In, "table", self.table.first(Self::table_bytes())),
            (Use::Out, "wide", self.wide.first(Self::wide_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawExpand> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawExpand {
            rows: self.rows,
            words: ground.address(self.words)?,
            table: ground.address(self.table)?,
            wide: ground.address(self.wide)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.expand)(&raw, queue) }, of.why)
    }
}

/// Read a four-stream residual and compute the four write gains
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mix {
    /// 1..=4096
    pub rows: i32,
    /// read: f32 [rows][4][2048], at a multiple of 4
    pub wide: Spot,
    /// read: half [4][2048], at a multiple of 16. x = flatten(RMS per stream)
    pub norm: Spot,
    /// read: half [256][8192], at a multiple of 16. z = SiLU(down*x / 4)
    pub down: Spot,
    /// read: half [8192][256], at a multiple of 16. m = sigmoid(up*z)
    pub up: Spot,
    /// read: half [4][8192], at a multiple of 16; may be missing. absent only at final read
    pub block: Option<Spot>,
    /// written: half [rows][2048], at a multiple of 16. mean over streams of x*m
    pub hidden: Spot,
    /// written: f32 [rows][4], at a multiple of 4. 2*sigmoid(block*x / 4), zero if absent
    pub gains: Spot,
    /// work space: f32 [rows][8192 + 256], at a multiple of 4
    pub scratch: Spot,
}

#[repr(C)]
pub(crate) struct RawMix {
    rows: i32,
    wide: u64,
    norm: u64,
    down: u64,
    up: u64,
    block: u64,
    hidden: u64,
    gains: u64,
    scratch: u64,
}
const _: () = assert!(size_of::<RawMix>() == 72 && std::mem::offset_of!(RawMix, scratch) == 64);

impl Mix {
    pub const NAME: &'static str = "state_mix";

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(2048)])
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

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `gains` has; none if the numbers make no size.
    pub fn gains_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4)])
    }

    /// So many bytes `scratch` has; none if the numbers make no size.
    pub fn scratch_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), plus(whole(8192), whole(256))])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4096)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 4)?;
        self.norm.takes("norm", Self::norm_bytes(), 16)?;
        self.down.takes("down", Self::down_bytes(), 16)?;
        self.up.takes("up", Self::up_bytes(), 16)?;
        self.block.map_or(Ok(()), |spot| spot.takes("block", Self::block_bytes(), 16))?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.gains.takes("gains", Self::gains_bytes(self.rows), 4)?;
        self.scratch.takes("scratch", Self::scratch_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "wide", self.wide.first(Self::wide_bytes(self.rows)))),
            Some((Use::In, "norm", self.norm.first(Self::norm_bytes()))),
            Some((Use::In, "down", self.down.first(Self::down_bytes()))),
            Some((Use::In, "up", self.up.first(Self::up_bytes()))),
            self.block.map(|spot| (Use::In, "block", spot.first(Self::block_bytes()))),
            Some((Use::Out, "hidden", self.hidden.first(Self::hidden_bytes(self.rows)))),
            Some((Use::Out, "gains", self.gains.first(Self::gains_bytes(self.rows)))),
            Some((Use::Work, "scratch", self.scratch.first(Self::scratch_bytes(self.rows)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawMix> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawMix {
            rows: self.rows,
            wide: ground.address(self.wide)?,
            norm: ground.address(self.norm)?,
            down: ground.address(self.down)?,
            up: ground.address(self.up)?,
            block: self.block.map_or(Ok(0), |spot| ground.address(spot))?,
            hidden: ground.address(self.hidden)?,
            gains: ground.address(self.gains)?,
            scratch: ground.address(self.scratch)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.mix)(&raw, queue) }, of.why)
    }
}

/// Add gains[s] times result into wide[s] for all four streams
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Inject {
    /// 1..=4096
    pub rows: i32,
    /// read: f32 [rows][4], at a multiple of 4
    pub gains: Spot,
    /// read: half [rows][2048], at a multiple of 16
    pub result: Spot,
    /// read and written: f32 [rows][4][2048], at a multiple of 4
    pub wide: Spot,
}

#[repr(C)]
pub(crate) struct RawInject {
    rows: i32,
    gains: u64,
    result: u64,
    wide: u64,
}
const _: () = assert!(size_of::<RawInject>() == 32 && std::mem::offset_of!(RawInject, wide) == 24);

impl Inject {
    pub const NAME: &'static str = "state_inject";

    /// So many bytes `gains` has; none if the numbers make no size.
    pub fn gains_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4)])
    }

    /// So many bytes `result` has; none if the numbers make no size.
    pub fn result_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(2048)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4096)?;
        self.gains.takes("gains", Self::gains_bytes(self.rows), 4)?;
        self.result.takes("result", Self::result_bytes(self.rows), 16)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "gains", self.gains.first(Self::gains_bytes(self.rows))),
            (Use::In, "result", self.result.first(Self::result_bytes(self.rows))),
            (Use::InOut, "wide", self.wide.first(Self::wide_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawInject> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawInject {
            rows: self.rows,
            gains: ground.address(self.gains)?,
            result: ground.address(self.result)?,
            wide: ground.address(self.wide)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.inject)(&raw, queue) }, of.why)
    }
}

/// Add gated n-gram values and their dilated convolution to the streams
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lexical {
    /// 1..=4096
    pub rows: i32,
    /// 1..=8. rows at up to 8, one final boundary for longer reads
    pub keep: i32,
    /// 0.005126953125
    pub scale: f32,
    /// read: u8 [rows][16][128], at a multiple of 16. E4M3FN times scale, host lookup, bigrams then trigrams
    pub features: Spot,
    /// read: half [8192][2048], at a multiple of 16
    pub key: Spot,
    /// read: half [2048][2048], at a multiple of 16. one projection shared across streams
    pub value: Spot,
    /// read: half [4][2048], at a multiple of 16. d = dot(RMS(key*features,nk),RMS(wide,nq))/sqrt(2048) per stream
    pub nk: Spot,
    /// read: half [4][2048], at a multiple of 16
    pub nq: Spot,
    /// read: half [4][2048], at a multiple of 16. g = sigmoid(sign(d)*sqrt(max(abs(d),1e-6))) * value projection
    pub nc: Spot,
    /// read: half [8192][4], at a multiple of 16. taps -9,-6,-3,0 on RMS(g,nc)
    pub conv: Spot,
    /// read: half [9][8192], at a multiple of 16. oldest first, normalized values
    pub past: Spot,
    /// written: half [keep][9][8192], at a multiple of 16
    pub history: Spot,
    /// read and written: f32 [rows][4][2048], at a multiple of 4. add g + SiLU(depthwise conv)
    pub wide: Spot,
    /// work space: f32 [rows][(8192 * 3) + 2048], at a multiple of 4
    pub scratch: Spot,
}

#[repr(C)]
pub(crate) struct RawLexical {
    rows: i32,
    keep: i32,
    scale: f32,
    features: u64,
    key: u64,
    value: u64,
    nk: u64,
    nq: u64,
    nc: u64,
    conv: u64,
    past: u64,
    history: u64,
    wide: u64,
    scratch: u64,
}
const _: () = assert!(size_of::<RawLexical>() == 104 && std::mem::offset_of!(RawLexical, scratch) == 96);

impl Lexical {
    pub const NAME: &'static str = "state_lexical";

    /// So many bytes `features` has; none if the numbers make no size.
    pub fn features_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[whole(rows), whole(16), whole(128)])
    }

    /// So many bytes `key` has; none if the numbers make no size.
    pub fn key_bytes() -> Option<u64> {
        bytes(16, &[whole(8192), whole(2048)])
    }

    /// So many bytes `value` has; none if the numbers make no size.
    pub fn value_bytes() -> Option<u64> {
        bytes(16, &[whole(2048), whole(2048)])
    }

    /// So many bytes `nk` has; none if the numbers make no size.
    pub fn nk_bytes() -> Option<u64> {
        bytes(16, &[whole(4), whole(2048)])
    }

    /// So many bytes `nq` has; none if the numbers make no size.
    pub fn nq_bytes() -> Option<u64> {
        bytes(16, &[whole(4), whole(2048)])
    }

    /// So many bytes `nc` has; none if the numbers make no size.
    pub fn nc_bytes() -> Option<u64> {
        bytes(16, &[whole(4), whole(2048)])
    }

    /// So many bytes `conv` has; none if the numbers make no size.
    pub fn conv_bytes() -> Option<u64> {
        bytes(16, &[whole(8192), whole(4)])
    }

    /// So many bytes `past` has; none if the numbers make no size.
    pub fn past_bytes() -> Option<u64> {
        bytes(16, &[whole(9), whole(8192)])
    }

    /// So many bytes `history` has; none if the numbers make no size.
    pub fn history_bytes(keep: i32) -> Option<u64> {
        bytes(16, &[whole(keep), whole(9), whole(8192)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(2048)])
    }

    /// So many bytes `scratch` has; none if the numbers make no size.
    pub fn scratch_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), plus(times(whole(8192), whole(3)), whole(2048))])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4096)?;
        range("keep", &[self.keep], 1..=8)?;
        self.features.takes("features", Self::features_bytes(self.rows), 16)?;
        self.key.takes("key", Self::key_bytes(), 16)?;
        self.value.takes("value", Self::value_bytes(), 16)?;
        self.nk.takes("nk", Self::nk_bytes(), 16)?;
        self.nq.takes("nq", Self::nq_bytes(), 16)?;
        self.nc.takes("nc", Self::nc_bytes(), 16)?;
        self.conv.takes("conv", Self::conv_bytes(), 16)?;
        self.past.takes("past", Self::past_bytes(), 16)?;
        self.history.takes("history", Self::history_bytes(self.keep), 16)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 4)?;
        self.scratch.takes("scratch", Self::scratch_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "features", self.features.first(Self::features_bytes(self.rows))),
            (Use::In, "key", self.key.first(Self::key_bytes())),
            (Use::In, "value", self.value.first(Self::value_bytes())),
            (Use::In, "nk", self.nk.first(Self::nk_bytes())),
            (Use::In, "nq", self.nq.first(Self::nq_bytes())),
            (Use::In, "nc", self.nc.first(Self::nc_bytes())),
            (Use::In, "conv", self.conv.first(Self::conv_bytes())),
            (Use::In, "past", self.past.first(Self::past_bytes())),
            (Use::Out, "history", self.history.first(Self::history_bytes(self.keep))),
            (Use::InOut, "wide", self.wide.first(Self::wide_bytes(self.rows))),
            (Use::Work, "scratch", self.scratch.first(Self::scratch_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLexical> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLexical {
            rows: self.rows,
            keep: self.keep,
            scale: self.scale,
            features: ground.address(self.features)?,
            key: ground.address(self.key)?,
            value: ground.address(self.value)?,
            nk: ground.address(self.nk)?,
            nq: ground.address(self.nq)?,
            nc: ground.address(self.nc)?,
            conv: ground.address(self.conv)?,
            past: ground.address(self.past)?,
            history: ground.address(self.history)?,
            wide: ground.address(self.wide)?,
            scratch: ground.address(self.scratch)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.lexical)(&raw, queue) }, of.why)
    }
}

/// Gated DeltaNet, one FP32 matrix per value head, in causal order
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Delta {
    /// 1..=4096
    pub rows: i32,
    /// 1..=8. rows at up to 8, or 1: the last one's only. One final boundary for longer reads
    pub keep: i32,
    /// read: half [rows][12352], at a multiple of 16. Q 2048, K 2048, V 4096, z 4096, b 32, a 32
    pub projected: Spot,
    /// read: half [8192][4], at a multiple of 16. -3,-2,-1,0 on raw QKV then SiLU
    pub conv: Spot,
    /// read: half [32], at a multiple of 16. A_log
    pub decay: Spot,
    /// read: half [32], at a multiple of 16. dt_bias
    pub bias: Spot,
    /// read: half [128], at a multiple of 16. plain w here, no +1
    pub norm: Spot,
    /// read: half [3][8192], at a multiple of 16. oldest first, raw QKV
    pub past: Spot,
    /// read: f32 [32][128][128], at a multiple of 4. [value head][key][value]
    pub before: Spot,
    /// written: half [keep][3][8192], at a multiple of 16
    pub history: Spot,
    /// written: f32 [keep][32][128][128], at a multiple of 4
    pub matrices: Spot,
    /// written: half [rows][32][128], at a multiple of 16
    pub output: Spot,
    /// work space: f32 [rows][8192], at a multiple of 4
    pub scratch: Spot,
}

#[repr(C)]
pub(crate) struct RawDelta {
    rows: i32,
    keep: i32,
    projected: u64,
    conv: u64,
    decay: u64,
    bias: u64,
    norm: u64,
    past: u64,
    before: u64,
    history: u64,
    matrices: u64,
    output: u64,
    scratch: u64,
}
const _: () = assert!(size_of::<RawDelta>() == 96 && std::mem::offset_of!(RawDelta, scratch) == 88);

impl Delta {
    pub const NAME: &'static str = "state_delta";

    /// So many bytes `projected` has; none if the numbers make no size.
    pub fn projected_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(12352)])
    }

    /// So many bytes `conv` has; none if the numbers make no size.
    pub fn conv_bytes() -> Option<u64> {
        bytes(16, &[whole(8192), whole(4)])
    }

    /// So many bytes `decay` has; none if the numbers make no size.
    pub fn decay_bytes() -> Option<u64> {
        bytes(16, &[whole(32)])
    }

    /// So many bytes `bias` has; none if the numbers make no size.
    pub fn bias_bytes() -> Option<u64> {
        bytes(16, &[whole(32)])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(16, &[whole(128)])
    }

    /// So many bytes `past` has; none if the numbers make no size.
    pub fn past_bytes() -> Option<u64> {
        bytes(16, &[whole(3), whole(8192)])
    }

    /// So many bytes `before` has; none if the numbers make no size.
    pub fn before_bytes() -> Option<u64> {
        bytes(32, &[whole(32), whole(128), whole(128)])
    }

    /// So many bytes `history` has; none if the numbers make no size.
    pub fn history_bytes(keep: i32) -> Option<u64> {
        bytes(16, &[whole(keep), whole(3), whole(8192)])
    }

    /// So many bytes `matrices` has; none if the numbers make no size.
    pub fn matrices_bytes(keep: i32) -> Option<u64> {
        bytes(32, &[whole(keep), whole(32), whole(128), whole(128)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(32), whole(128)])
    }

    /// So many bytes `scratch` has; none if the numbers make no size.
    pub fn scratch_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(8192)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4096)?;
        range("keep", &[self.keep], 1..=8)?;
        self.projected.takes("projected", Self::projected_bytes(self.rows), 16)?;
        self.conv.takes("conv", Self::conv_bytes(), 16)?;
        self.decay.takes("decay", Self::decay_bytes(), 16)?;
        self.bias.takes("bias", Self::bias_bytes(), 16)?;
        self.norm.takes("norm", Self::norm_bytes(), 16)?;
        self.past.takes("past", Self::past_bytes(), 16)?;
        self.before.takes("before", Self::before_bytes(), 4)?;
        self.history.takes("history", Self::history_bytes(self.keep), 16)?;
        self.matrices.takes("matrices", Self::matrices_bytes(self.keep), 4)?;
        self.output.takes("output", Self::output_bytes(self.rows), 16)?;
        self.scratch.takes("scratch", Self::scratch_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "projected", self.projected.first(Self::projected_bytes(self.rows))),
            (Use::In, "conv", self.conv.first(Self::conv_bytes())),
            (Use::In, "decay", self.decay.first(Self::decay_bytes())),
            (Use::In, "bias", self.bias.first(Self::bias_bytes())),
            (Use::In, "norm", self.norm.first(Self::norm_bytes())),
            (Use::In, "past", self.past.first(Self::past_bytes())),
            (Use::In, "before", self.before.first(Self::before_bytes())),
            (Use::Out, "history", self.history.first(Self::history_bytes(self.keep))),
            (Use::Out, "matrices", self.matrices.first(Self::matrices_bytes(self.keep))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
            (Use::Work, "scratch", self.scratch.first(Self::scratch_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawDelta> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawDelta {
            rows: self.rows,
            keep: self.keep,
            projected: ground.address(self.projected)?,
            conv: ground.address(self.conv)?,
            decay: ground.address(self.decay)?,
            bias: ground.address(self.bias)?,
            norm: ground.address(self.norm)?,
            past: ground.address(self.past)?,
            before: ground.address(self.before)?,
            history: ground.address(self.history)?,
            matrices: ground.address(self.matrices)?,
            output: ground.address(self.output)?,
            scratch: ground.address(self.scratch)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.delta)(&raw, queue) }, of.why)
    }
}

/// Inject the previous result during the next RMS read
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AddMix {
    /// 1..=4096
    pub rows: i32,
    /// read: half [rows][2048], at a multiple of 16
    pub result: Spot,
    /// read and written: f32 [rows][4][2048], at a multiple of 4
    pub wide: Spot,
    /// read: half [4][2048], at a multiple of 16
    pub norm: Spot,
    /// read: half [256][8192], at a multiple of 16
    pub down: Spot,
    /// read: half [8192][256], at a multiple of 16
    pub up: Spot,
    /// read: half [4][8192], at a multiple of 16; may be missing
    pub block: Option<Spot>,
    /// written: half [rows][2048], at a multiple of 16
    pub hidden: Spot,
    /// read and written: f32 [rows][4], at a multiple of 4
    pub gains: Spot,
    /// work space: f32 [rows][8192 + 256], at a multiple of 4
    pub scratch: Spot,
}

#[repr(C)]
pub(crate) struct RawAddMix {
    rows: i32,
    result: u64,
    wide: u64,
    norm: u64,
    down: u64,
    up: u64,
    block: u64,
    hidden: u64,
    gains: u64,
    scratch: u64,
}
const _: () = assert!(size_of::<RawAddMix>() == 80 && std::mem::offset_of!(RawAddMix, scratch) == 72);

impl AddMix {
    pub const NAME: &'static str = "state_add_mix";

    /// So many bytes `result` has; none if the numbers make no size.
    pub fn result_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(2048)])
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

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `gains` has; none if the numbers make no size.
    pub fn gains_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4)])
    }

    /// So many bytes `scratch` has; none if the numbers make no size.
    pub fn scratch_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), plus(whole(8192), whole(256))])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4096)?;
        self.result.takes("result", Self::result_bytes(self.rows), 16)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 4)?;
        self.norm.takes("norm", Self::norm_bytes(), 16)?;
        self.down.takes("down", Self::down_bytes(), 16)?;
        self.up.takes("up", Self::up_bytes(), 16)?;
        self.block.map_or(Ok(()), |spot| spot.takes("block", Self::block_bytes(), 16))?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.gains.takes("gains", Self::gains_bytes(self.rows), 4)?;
        self.scratch.takes("scratch", Self::scratch_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "result", self.result.first(Self::result_bytes(self.rows)))),
            Some((Use::InOut, "wide", self.wide.first(Self::wide_bytes(self.rows)))),
            Some((Use::In, "norm", self.norm.first(Self::norm_bytes()))),
            Some((Use::In, "down", self.down.first(Self::down_bytes()))),
            Some((Use::In, "up", self.up.first(Self::up_bytes()))),
            self.block.map(|spot| (Use::In, "block", spot.first(Self::block_bytes()))),
            Some((Use::Out, "hidden", self.hidden.first(Self::hidden_bytes(self.rows)))),
            Some((Use::InOut, "gains", self.gains.first(Self::gains_bytes(self.rows)))),
            Some((Use::Work, "scratch", self.scratch.first(Self::scratch_bytes(self.rows)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawAddMix> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawAddMix {
            rows: self.rows,
            result: ground.address(self.result)?,
            wide: ground.address(self.wide)?,
            norm: ground.address(self.norm)?,
            down: ground.address(self.down)?,
            up: ground.address(self.up)?,
            block: self.block.map_or(Ok(0), |spot| ground.address(spot))?,
            hidden: ground.address(self.hidden)?,
            gains: ground.address(self.gains)?,
            scratch: ground.address(self.scratch)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.add_mix)(&raw, queue) }, of.why)
    }
}

/// Repeat each embedding along three streams
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Triple {
    /// 1..=4096
    pub rows: i32,
    /// read: half [rows][3072], at a multiple of 16
    pub input: Spot,
    /// written: half [rows][3][3072], at a multiple of 16
    pub wide: Spot,
}

#[repr(C)]
pub(crate) struct RawTriple {
    rows: i32,
    input: u64,
    wide: u64,
}
const _: () = assert!(size_of::<RawTriple>() == 24 && std::mem::offset_of!(RawTriple, wide) == 16);

impl Triple {
    pub const NAME: &'static str = "state_triple";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(3072)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(3), whole(3072)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4096)?;
        self.input.takes("input", Self::input_bytes(self.rows), 16)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows))),
            (Use::Out, "wide", self.wide.first(Self::wide_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawTriple> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawTriple {
            rows: self.rows,
            input: ground.address(self.input)?,
            wide: ground.address(self.wide)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.triple)(&raw, queue) }, of.why)
    }
}

/// RMS of the sigmoid-weighted sum of three residual streams
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReadThree {
    /// 1..=4096
    pub rows: i32,
    /// read: half [rows][3][3072], at a multiple of 16
    pub wide: Spot,
    /// read: half [3], at a multiple of 16
    pub read: Spot,
    /// read: half [3072], at a multiple of 16
    pub norm: Spot,
    /// written: half [rows][3072], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawReadThree {
    rows: i32,
    wide: u64,
    read: u64,
    norm: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawReadThree>() == 40 && std::mem::offset_of!(RawReadThree, output) == 32);

impl ReadThree {
    pub const NAME: &'static str = "state_read_three";

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(3), whole(3072)])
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
        range("rows", &[self.rows], 1..=4096)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 16)?;
        self.read.takes("read", Self::read_bytes(), 16)?;
        self.norm.takes("norm", Self::norm_bytes(), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "wide", self.wide.first(Self::wide_bytes(self.rows))),
            (Use::In, "read", self.read.first(Self::read_bytes())),
            (Use::In, "norm", self.norm.first(Self::norm_bytes())),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawReadThree> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawReadThree {
            rows: self.rows,
            wide: ground.address(self.wide)?,
            read: ground.address(self.read)?,
            norm: ground.address(self.norm)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.read_three)(&raw, queue) }, of.why)
    }
}

/// Retain old streams and add one update or shared plus routed
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WriteThree {
    /// 1..=4096
    pub rows: i32,
    /// read and written: half [rows][3][3072], at a multiple of 16
    pub wide: Spot,
    /// read: half [3], at a multiple of 16
    pub write: Spot,
    /// read: half [3], at a multiple of 16
    pub retention: Spot,
    /// read: half [rows][3072], at a multiple of 16
    pub update: Spot,
    /// read: half [rows][3072], at a multiple of 16; may be missing
    pub routed: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawWriteThree {
    rows: i32,
    wide: u64,
    write: u64,
    retention: u64,
    update: u64,
    routed: u64,
}
const _: () = assert!(size_of::<RawWriteThree>() == 48 && std::mem::offset_of!(RawWriteThree, routed) == 40);

impl WriteThree {
    pub const NAME: &'static str = "state_write_three";

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(3), whole(3072)])
    }

    /// So many bytes `write` has; none if the numbers make no size.
    pub fn write_bytes() -> Option<u64> {
        bytes(16, &[whole(3)])
    }

    /// So many bytes `retention` has; none if the numbers make no size.
    pub fn retention_bytes() -> Option<u64> {
        bytes(16, &[whole(3)])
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
        range("rows", &[self.rows], 1..=4096)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 16)?;
        self.write.takes("write", Self::write_bytes(), 16)?;
        self.retention.takes("retention", Self::retention_bytes(), 16)?;
        self.update.takes("update", Self::update_bytes(self.rows), 16)?;
        self.routed.map_or(Ok(()), |spot| spot.takes("routed", Self::routed_bytes(self.rows), 16))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "wide", self.wide.first(Self::wide_bytes(self.rows)))),
            Some((Use::In, "write", self.write.first(Self::write_bytes()))),
            Some((Use::In, "retention", self.retention.first(Self::retention_bytes()))),
            Some((Use::In, "update", self.update.first(Self::update_bytes(self.rows)))),
            self.routed.map(|spot| (Use::In, "routed", spot.first(Self::routed_bytes(self.rows)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawWriteThree> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawWriteThree {
            rows: self.rows,
            wide: ground.address(self.wide)?,
            write: ground.address(self.write)?,
            retention: ground.address(self.retention)?,
            update: ground.address(self.update)?,
            routed: self.routed.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.write_three)(&raw, queue) }, of.why)
    }
}

/// TP4 prompt ordered expert sum, local norm and up projection by quarters
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NanoReadLatent {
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
pub(crate) struct RawNanoReadLatent {
    rank: i32,
    cards: i32,
    stride: i32,
    box0: u64,
    box1: u64,
    box2: u64,
    box3: u64,
    rows: i32,
    input: u64,
    norm: u64,
    matrix: u64,
    mid: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawNanoReadLatent>() == 96 && std::mem::offset_of!(RawNanoReadLatent, output) == 88);

impl NanoReadLatent {
    pub const NAME: &'static str = "state_nano_read_latent";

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
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 4..=4)?;
        range("stride", &[self.stride], 16..=1073741824)?;
        self.box0.takes("box0", Self::box0_bytes(self.cards, self.stride), 16)?;
        self.box1.takes("box1", Self::box1_bytes(self.cards, self.stride), 16)?;
        self.box2.takes("box2", Self::box2_bytes(self.cards, self.stride), 16)?;
        self.box3.takes("box3", Self::box3_bytes(self.cards, self.stride), 16)?;
        range("rows", &[self.rows], 512..=4096)?;
        self.input.takes("input", Self::input_bytes(self.rows), 16)?;
        self.norm.takes("norm", Self::norm_bytes(), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        self.mid.takes("mid", Self::mid_bytes(self.rows), 16)?;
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
            (Use::In, "norm", self.norm.first(Self::norm_bytes())),
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes())),
            (Use::Work, "mid", self.mid.first(Self::mid_bytes(self.rows))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawNanoReadLatent> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawNanoReadLatent {
            rank: self.rank,
            cards: self.cards,
            stride: self.stride,
            box0: ground.address(self.box0)?,
            box1: ground.address(self.box1)?,
            box2: ground.address(self.box2)?,
            box3: ground.address(self.box3)?,
            rows: self.rows,
            input: ground.address(self.input)?,
            norm: ground.address(self.norm)?,
            matrix: ground.address(self.matrix)?,
            mid: ground.address(self.mid)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.nano_read_latent)(&raw, queue) }, of.why)
    }
}

/// TP4 whole projection and three-stream update on the rank's quarter only
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NanoReadOwn {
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
    /// 384..=3072
    pub width: i32,
    /// read: half [rows][width], at a multiple of 16. mixer columns or full FFN rows of this rank
    pub input: Spot,
    /// read: half [3072][4 * width], at a multiple of 16
    pub matrix: Spot,
    /// work space: half [rows][width], at a multiple of 16; may be missing
    pub heads: Option<Spot>,
    /// work space: half [rows / 4][3072], at a multiple of 16
    pub partial: Spot,
    /// read and written: half [rows / 4][3][3072], at a multiple of 16
    pub wide: Spot,
    /// read: half [3], at a multiple of 16
    pub write: Spot,
    /// read: half [3], at a multiple of 16
    pub retention: Spot,
    /// read: half [rows / 4][3072], at a multiple of 16; may be missing
    pub routed: Option<Spot>,
    /// read: half [3], at a multiple of 16; may be missing
    pub read: Option<Spot>,
    /// read: half [3072], at a multiple of 16; may be missing
    pub norm: Option<Spot>,
    /// written: half [rows / 4][3072], at a multiple of 16; may be missing
    pub output: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawNanoReadOwn {
    rank: i32,
    cards: i32,
    stride: i32,
    box0: u64,
    box1: u64,
    box2: u64,
    box3: u64,
    rows: i32,
    width: i32,
    input: u64,
    matrix: u64,
    heads: u64,
    partial: u64,
    wide: u64,
    write: u64,
    retention: u64,
    routed: u64,
    read: u64,
    norm: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawNanoReadOwn>() == 144 && std::mem::offset_of!(RawNanoReadOwn, output) == 136);

impl NanoReadOwn {
    pub const NAME: &'static str = "state_nano_read_own";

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
    pub fn input_bytes(rows: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(width)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes(width: i32) -> Option<u64> {
        bytes(16, &[whole(3072), times(whole(4), whole(width))])
    }

    /// So many bytes `heads` has; none if the numbers make no size.
    pub fn heads_bytes(rows: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(width)])
    }

    /// So many bytes `partial` has; none if the numbers make no size.
    pub fn partial_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[over(whole(rows), whole(4)), whole(3072)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[over(whole(rows), whole(4)), whole(3), whole(3072)])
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
        bytes(16, &[over(whole(rows), whole(4)), whole(3072)])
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
        bytes(16, &[over(whole(rows), whole(4)), whole(3072)])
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
        range("width", &[self.width], 384..=3072)?;
        self.input.takes("input", Self::input_bytes(self.rows, self.width), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(self.width), 16)?;
        self.heads.map_or(Ok(()), |spot| spot.takes("heads", Self::heads_bytes(self.rows, self.width), 16))?;
        self.partial.takes("partial", Self::partial_bytes(self.rows), 16)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 16)?;
        self.write.takes("write", Self::write_bytes(), 16)?;
        self.retention.takes("retention", Self::retention_bytes(), 16)?;
        self.routed.map_or(Ok(()), |spot| spot.takes("routed", Self::routed_bytes(self.rows), 16))?;
        self.read.map_or(Ok(()), |spot| spot.takes("read", Self::read_bytes(), 16))?;
        self.norm.map_or(Ok(()), |spot| spot.takes("norm", Self::norm_bytes(), 16))?;
        self.output.map_or(Ok(()), |spot| spot.takes("output", Self::output_bytes(self.rows), 16))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "box0", self.box0.first(Self::box0_bytes(self.cards, self.stride)))),
            Some((Use::InOut, "box1", self.box1.first(Self::box1_bytes(self.cards, self.stride)))),
            Some((Use::InOut, "box2", self.box2.first(Self::box2_bytes(self.cards, self.stride)))),
            Some((Use::InOut, "box3", self.box3.first(Self::box3_bytes(self.cards, self.stride)))),
            Some((Use::In, "input", self.input.first(Self::input_bytes(self.rows, self.width)))),
            Some((Use::In, "matrix", self.matrix.first(Self::matrix_bytes(self.width)))),
            self.heads.map(|spot| (Use::Work, "heads", spot.first(Self::heads_bytes(self.rows, self.width)))),
            Some((Use::Work, "partial", self.partial.first(Self::partial_bytes(self.rows)))),
            Some((Use::InOut, "wide", self.wide.first(Self::wide_bytes(self.rows)))),
            Some((Use::In, "write", self.write.first(Self::write_bytes()))),
            Some((Use::In, "retention", self.retention.first(Self::retention_bytes()))),
            self.routed.map(|spot| (Use::In, "routed", spot.first(Self::routed_bytes(self.rows)))),
            self.read.map(|spot| (Use::In, "read", spot.first(Self::read_bytes()))),
            self.norm.map(|spot| (Use::In, "norm", spot.first(Self::norm_bytes()))),
            self.output.map(|spot| (Use::Out, "output", spot.first(Self::output_bytes(self.rows)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawNanoReadOwn> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawNanoReadOwn {
            rank: self.rank,
            cards: self.cards,
            stride: self.stride,
            box0: ground.address(self.box0)?,
            box1: ground.address(self.box1)?,
            box2: ground.address(self.box2)?,
            box3: ground.address(self.box3)?,
            rows: self.rows,
            width: self.width,
            input: ground.address(self.input)?,
            matrix: ground.address(self.matrix)?,
            heads: self.heads.map_or(Ok(0), |spot| ground.address(spot))?,
            partial: ground.address(self.partial)?,
            wide: ground.address(self.wide)?,
            write: ground.address(self.write)?,
            retention: ground.address(self.retention)?,
            routed: self.routed.map_or(Ok(0), |spot| ground.address(spot))?,
            read: self.read.map_or(Ok(0), |spot| ground.address(spot))?,
            norm: self.norm.map_or(Ok(0), |spot| ground.address(spot))?,
            output: self.output.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.nano_read_own)(&raw, queue) }, of.why)
    }
}

/// From one mixer of a long pass to the next, on the card that keeps a row: output product, streams, feed-forward, router and the next recurrence's product in one launch
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NanoBetween {
    /// 0..=3
    pub rank: i32,
    /// 1..=4. one: a test on one card, where what the others send lies there already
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
    /// 0..=4095
    pub first: i32,
    /// 1..=1024
    pub own: i32,
    /// 1..=320. so many take tiles from the line
    pub blocks: i32,
    /// 64..=4096. what the mixer made of a row: 1536 numbers of a recurrence, 4096 of an attention, or the 3072 of a word
    pub heads: i32,
    /// 0..=12288. columns of w1; 0: no feed-forward product
    pub inner: i32,
    /// read: half [own][heads], at a multiple of 16
    pub mixed: Spot,
    /// read: half [3072][heads], at a multiple of 16; may be missing. none: `mixed` are the words' numbers, with which the streams begin
    pub out: Option<Spot>,
    /// read: half [3], at a multiple of 16; may be missing
    pub write: Option<Spot>,
    /// read: half [3], at a multiple of 16; may be missing
    pub keep: Option<Spot>,
    /// read and written: half [own][3][3072], at a multiple of 16; may be missing
    pub streams: Option<Spot>,
    /// written: half [own][3][3072], at a multiple of 16; may be missing. in place of `streams` where they begin
    pub begun: Option<Spot>,
    /// read: half [3], at a multiple of 16; may be missing
    pub feed_read: Option<Spot>,
    /// read: half [3072], at a multiple of 16; may be missing
    pub feed_norm: Option<Spot>,
    /// read: half [inner][3072], at a multiple of 16; may be missing
    pub w1: Option<Spot>,
    /// read: half [3072][inner], at a multiple of 16; may be missing
    pub w2: Option<Spot>,
    /// read: half [3], at a multiple of 16; may be missing
    pub feed_write: Option<Spot>,
    /// read: half [3], at a multiple of 16; may be missing
    pub feed_keep: Option<Spot>,
    /// read: half [4][up(rows, 4) / 4][768], at a multiple of 16; may be missing. the experts' sums of the four cards for this card's rows
    pub shares: Option<Spot>,
    /// read: half [768], at a multiple of 16; may be missing
    pub shares_norm: Option<Spot>,
    /// read: half [3072][768], at a multiple of 16; may be missing
    pub up: Option<Spot>,
    /// read: half [3], at a multiple of 16. the read of the next mixer, or of the end
    pub next_read: Spot,
    /// read: half [3072], at a multiple of 16
    pub next_norm: Spot,
    /// read: half [3], at a multiple of 16; may be missing. the next layer's shortcut to its router
    pub short_read: Option<Spot>,
    /// read: half [3072], at a multiple of 16; may be missing
    pub short_norm: Option<Spot>,
    /// read: half [512][3072], at a multiple of 16; may be missing
    pub gate: Option<Spot>,
    /// read: f32 [512], at a multiple of 4; may be missing
    pub bias: Option<Spot>,
    /// read: half [768][3072], at a multiple of 16; may be missing
    pub down: Option<Spot>,
    /// read: half [4632][3072], at a multiple of 16; may be missing. the next recurrence's matrix
    pub project: Option<Spot>,
    /// written: half [rows][4632], at a multiple of 16; may be missing
    pub projected: Option<Spot>,
    /// work space: half [own][3072], at a multiple of 16; may be missing
    pub fed: Option<Spot>,
    /// work space: f32 [own][32], at a multiple of 16; may be missing
    pub fed_sizes: Option<Spot>,
    /// work space: half [own][inner], at a multiple of 16; may be missing
    pub hidden: Option<Spot>,
    /// work space: half [own][768], at a multiple of 16; may be missing
    pub summed: Option<Spot>,
    /// work space: half [own][3072], at a multiple of 16; may be missing
    pub shortcut: Option<Spot>,
    /// work space: f32 [own][32], at a multiple of 16; may be missing
    pub short_sizes: Option<Spot>,
    /// work space: f32 [own][512], at a multiple of 16; may be missing
    pub logits: Option<Spot>,
    /// read and written: half [rows][3072], at a multiple of 16; may be missing. on card 0: the next mixer's input before its norm
    pub seen0: Option<Spot>,
    /// read and written: half [rows][3072], at a multiple of 16; may be missing. on card 1: the next mixer's input before its norm
    pub seen1: Option<Spot>,
    /// read and written: half [rows][3072], at a multiple of 16; may be missing. on card 2: the next mixer's input before its norm
    pub seen2: Option<Spot>,
    /// read and written: half [rows][3072], at a multiple of 16; may be missing. on card 3: the next mixer's input before its norm
    pub seen3: Option<Spot>,
    /// read and written: f32 [rows][32], at a multiple of 16; may be missing. on card 0: its squares in 24 parts
    pub sizes0: Option<Spot>,
    /// read and written: f32 [rows][32], at a multiple of 16; may be missing. on card 1: its squares in 24 parts
    pub sizes1: Option<Spot>,
    /// read and written: f32 [rows][32], at a multiple of 16; may be missing. on card 2: its squares in 24 parts
    pub sizes2: Option<Spot>,
    /// read and written: f32 [rows][32], at a multiple of 16; may be missing. on card 3: its squares in 24 parts
    pub sizes3: Option<Spot>,
    /// read and written: half [rows][768], at a multiple of 16; may be missing. on card 0: what the experts take
    pub latent0: Option<Spot>,
    /// read and written: half [rows][768], at a multiple of 16; may be missing. on card 1: what the experts take
    pub latent1: Option<Spot>,
    /// read and written: half [rows][768], at a multiple of 16; may be missing. on card 2: what the experts take
    pub latent2: Option<Spot>,
    /// read and written: half [rows][768], at a multiple of 16; may be missing. on card 3: what the experts take
    pub latent3: Option<Spot>,
    /// read and written: i32 [rows][10], at a multiple of 8; may be missing
    pub ids0: Option<Spot>,
    /// read and written: i32 [rows][10], at a multiple of 8; may be missing
    pub ids1: Option<Spot>,
    /// read and written: i32 [rows][10], at a multiple of 8; may be missing
    pub ids2: Option<Spot>,
    /// read and written: i32 [rows][10], at a multiple of 8; may be missing
    pub ids3: Option<Spot>,
    /// read and written: f32 [rows][10], at a multiple of 8; may be missing
    pub gains0: Option<Spot>,
    /// read and written: f32 [rows][10], at a multiple of 8; may be missing
    pub gains1: Option<Spot>,
    /// read and written: f32 [rows][10], at a multiple of 8; may be missing
    pub gains2: Option<Spot>,
    /// read and written: f32 [rows][10], at a multiple of 8; may be missing
    pub gains3: Option<Spot>,
    /// read and written: i32 [256], at a multiple of 16; may be missing
    pub desk0: Option<Spot>,
    /// read and written: i32 [256], at a multiple of 16; may be missing
    pub desk1: Option<Spot>,
    /// read and written: i32 [256], at a multiple of 16; may be missing
    pub desk2: Option<Spot>,
    /// read and written: i32 [256], at a multiple of 16; may be missing
    pub desk3: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawNanoBetween {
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
    blocks: i32,
    heads: i32,
    inner: i32,
    mixed: u64,
    out: u64,
    write: u64,
    keep: u64,
    streams: u64,
    begun: u64,
    feed_read: u64,
    feed_norm: u64,
    w1: u64,
    w2: u64,
    feed_write: u64,
    feed_keep: u64,
    shares: u64,
    shares_norm: u64,
    up: u64,
    next_read: u64,
    next_norm: u64,
    short_read: u64,
    short_norm: u64,
    gate: u64,
    bias: u64,
    down: u64,
    project: u64,
    projected: u64,
    fed: u64,
    fed_sizes: u64,
    hidden: u64,
    summed: u64,
    shortcut: u64,
    short_sizes: u64,
    logits: u64,
    seen0: u64,
    seen1: u64,
    seen2: u64,
    seen3: u64,
    sizes0: u64,
    sizes1: u64,
    sizes2: u64,
    sizes3: u64,
    latent0: u64,
    latent1: u64,
    latent2: u64,
    latent3: u64,
    ids0: u64,
    ids1: u64,
    ids2: u64,
    ids3: u64,
    gains0: u64,
    gains1: u64,
    gains2: u64,
    gains3: u64,
    desk0: u64,
    desk1: u64,
    desk2: u64,
    desk3: u64,
}
const _: () = assert!(size_of::<RawNanoBetween>() == 512 && std::mem::offset_of!(RawNanoBetween, desk3) == 504);

impl NanoBetween {
    pub const NAME: &'static str = "state_nano_between";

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

    /// So many bytes `mixed` has; none if the numbers make no size.
    pub fn mixed_bytes(own: i32, heads: i32) -> Option<u64> {
        bytes(16, &[whole(own), whole(heads)])
    }

    /// So many bytes `out` has; none if the numbers make no size.
    pub fn out_bytes(heads: i32) -> Option<u64> {
        bytes(16, &[whole(3072), whole(heads)])
    }

    /// So many bytes `write` has; none if the numbers make no size.
    pub fn write_bytes() -> Option<u64> {
        bytes(16, &[whole(3)])
    }

    /// So many bytes `keep` has; none if the numbers make no size.
    pub fn keep_bytes() -> Option<u64> {
        bytes(16, &[whole(3)])
    }

    /// So many bytes `streams` has; none if the numbers make no size.
    pub fn streams_bytes(own: i32) -> Option<u64> {
        bytes(16, &[whole(own), whole(3), whole(3072)])
    }

    /// So many bytes `begun` has; none if the numbers make no size.
    pub fn begun_bytes(own: i32) -> Option<u64> {
        bytes(16, &[whole(own), whole(3), whole(3072)])
    }

    /// So many bytes `feed_read` has; none if the numbers make no size.
    pub fn feed_read_bytes() -> Option<u64> {
        bytes(16, &[whole(3)])
    }

    /// So many bytes `feed_norm` has; none if the numbers make no size.
    pub fn feed_norm_bytes() -> Option<u64> {
        bytes(16, &[whole(3072)])
    }

    /// So many bytes `w1` has; none if the numbers make no size.
    pub fn w1_bytes(inner: i32) -> Option<u64> {
        bytes(16, &[whole(inner), whole(3072)])
    }

    /// So many bytes `w2` has; none if the numbers make no size.
    pub fn w2_bytes(inner: i32) -> Option<u64> {
        bytes(16, &[whole(3072), whole(inner)])
    }

    /// So many bytes `feed_write` has; none if the numbers make no size.
    pub fn feed_write_bytes() -> Option<u64> {
        bytes(16, &[whole(3)])
    }

    /// So many bytes `feed_keep` has; none if the numbers make no size.
    pub fn feed_keep_bytes() -> Option<u64> {
        bytes(16, &[whole(3)])
    }

    /// So many bytes `shares` has; none if the numbers make no size.
    pub fn shares_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(4), over(up(whole(rows), whole(4)), whole(4)), whole(768)])
    }

    /// So many bytes `shares_norm` has; none if the numbers make no size.
    pub fn shares_norm_bytes() -> Option<u64> {
        bytes(16, &[whole(768)])
    }

    /// So many bytes `up` has; none if the numbers make no size.
    pub fn up_bytes() -> Option<u64> {
        bytes(16, &[whole(3072), whole(768)])
    }

    /// So many bytes `next_read` has; none if the numbers make no size.
    pub fn next_read_bytes() -> Option<u64> {
        bytes(16, &[whole(3)])
    }

    /// So many bytes `next_norm` has; none if the numbers make no size.
    pub fn next_norm_bytes() -> Option<u64> {
        bytes(16, &[whole(3072)])
    }

    /// So many bytes `short_read` has; none if the numbers make no size.
    pub fn short_read_bytes() -> Option<u64> {
        bytes(16, &[whole(3)])
    }

    /// So many bytes `short_norm` has; none if the numbers make no size.
    pub fn short_norm_bytes() -> Option<u64> {
        bytes(16, &[whole(3072)])
    }

    /// So many bytes `gate` has; none if the numbers make no size.
    pub fn gate_bytes() -> Option<u64> {
        bytes(16, &[whole(512), whole(3072)])
    }

    /// So many bytes `bias` has; none if the numbers make no size.
    pub fn bias_bytes() -> Option<u64> {
        bytes(32, &[whole(512)])
    }

    /// So many bytes `down` has; none if the numbers make no size.
    pub fn down_bytes() -> Option<u64> {
        bytes(16, &[whole(768), whole(3072)])
    }

    /// So many bytes `project` has; none if the numbers make no size.
    pub fn project_bytes() -> Option<u64> {
        bytes(16, &[whole(4632), whole(3072)])
    }

    /// So many bytes `projected` has; none if the numbers make no size.
    pub fn projected_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(4632)])
    }

    /// So many bytes `fed` has; none if the numbers make no size.
    pub fn fed_bytes(own: i32) -> Option<u64> {
        bytes(16, &[whole(own), whole(3072)])
    }

    /// So many bytes `fed_sizes` has; none if the numbers make no size.
    pub fn fed_sizes_bytes(own: i32) -> Option<u64> {
        bytes(32, &[whole(own), whole(32)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(own: i32, inner: i32) -> Option<u64> {
        bytes(16, &[whole(own), whole(inner)])
    }

    /// So many bytes `summed` has; none if the numbers make no size.
    pub fn summed_bytes(own: i32) -> Option<u64> {
        bytes(16, &[whole(own), whole(768)])
    }

    /// So many bytes `shortcut` has; none if the numbers make no size.
    pub fn shortcut_bytes(own: i32) -> Option<u64> {
        bytes(16, &[whole(own), whole(3072)])
    }

    /// So many bytes `short_sizes` has; none if the numbers make no size.
    pub fn short_sizes_bytes(own: i32) -> Option<u64> {
        bytes(32, &[whole(own), whole(32)])
    }

    /// So many bytes `logits` has; none if the numbers make no size.
    pub fn logits_bytes(own: i32) -> Option<u64> {
        bytes(32, &[whole(own), whole(512)])
    }

    /// So many bytes `seen0` has; none if the numbers make no size.
    pub fn seen0_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(3072)])
    }

    /// So many bytes `seen1` has; none if the numbers make no size.
    pub fn seen1_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(3072)])
    }

    /// So many bytes `seen2` has; none if the numbers make no size.
    pub fn seen2_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(3072)])
    }

    /// So many bytes `seen3` has; none if the numbers make no size.
    pub fn seen3_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(3072)])
    }

    /// So many bytes `sizes0` has; none if the numbers make no size.
    pub fn sizes0_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(32)])
    }

    /// So many bytes `sizes1` has; none if the numbers make no size.
    pub fn sizes1_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(32)])
    }

    /// So many bytes `sizes2` has; none if the numbers make no size.
    pub fn sizes2_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(32)])
    }

    /// So many bytes `sizes3` has; none if the numbers make no size.
    pub fn sizes3_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(32)])
    }

    /// So many bytes `latent0` has; none if the numbers make no size.
    pub fn latent0_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(768)])
    }

    /// So many bytes `latent1` has; none if the numbers make no size.
    pub fn latent1_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(768)])
    }

    /// So many bytes `latent2` has; none if the numbers make no size.
    pub fn latent2_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(768)])
    }

    /// So many bytes `latent3` has; none if the numbers make no size.
    pub fn latent3_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(768)])
    }

    /// So many bytes `ids0` has; none if the numbers make no size.
    pub fn ids0_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(10)])
    }

    /// So many bytes `ids1` has; none if the numbers make no size.
    pub fn ids1_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(10)])
    }

    /// So many bytes `ids2` has; none if the numbers make no size.
    pub fn ids2_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(10)])
    }

    /// So many bytes `ids3` has; none if the numbers make no size.
    pub fn ids3_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(10)])
    }

    /// So many bytes `gains0` has; none if the numbers make no size.
    pub fn gains0_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(10)])
    }

    /// So many bytes `gains1` has; none if the numbers make no size.
    pub fn gains1_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(10)])
    }

    /// So many bytes `gains2` has; none if the numbers make no size.
    pub fn gains2_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(10)])
    }

    /// So many bytes `gains3` has; none if the numbers make no size.
    pub fn gains3_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(10)])
    }

    /// So many bytes `desk0` has; none if the numbers make no size.
    pub fn desk0_bytes() -> Option<u64> {
        bytes(32, &[whole(256)])
    }

    /// So many bytes `desk1` has; none if the numbers make no size.
    pub fn desk1_bytes() -> Option<u64> {
        bytes(32, &[whole(256)])
    }

    /// So many bytes `desk2` has; none if the numbers make no size.
    pub fn desk2_bytes() -> Option<u64> {
        bytes(32, &[whole(256)])
    }

    /// So many bytes `desk3` has; none if the numbers make no size.
    pub fn desk3_bytes() -> Option<u64> {
        bytes(32, &[whole(256)])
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
        range("first", &[self.first], 0..=4095)?;
        range("own", &[self.own], 1..=1024)?;
        range("blocks", &[self.blocks], 1..=320)?;
        range("heads", &[self.heads], 64..=4096)?;
        range("inner", &[self.inner], 0..=12288)?;
        self.mixed.takes("mixed", Self::mixed_bytes(self.own, self.heads), 16)?;
        self.out.map_or(Ok(()), |spot| spot.takes("out", Self::out_bytes(self.heads), 16))?;
        self.write.map_or(Ok(()), |spot| spot.takes("write", Self::write_bytes(), 16))?;
        self.keep.map_or(Ok(()), |spot| spot.takes("keep", Self::keep_bytes(), 16))?;
        self.streams.map_or(Ok(()), |spot| spot.takes("streams", Self::streams_bytes(self.own), 16))?;
        self.begun.map_or(Ok(()), |spot| spot.takes("begun", Self::begun_bytes(self.own), 16))?;
        self.feed_read.map_or(Ok(()), |spot| spot.takes("feed_read", Self::feed_read_bytes(), 16))?;
        self.feed_norm.map_or(Ok(()), |spot| spot.takes("feed_norm", Self::feed_norm_bytes(), 16))?;
        self.w1.map_or(Ok(()), |spot| spot.takes("w1", Self::w1_bytes(self.inner), 16))?;
        self.w2.map_or(Ok(()), |spot| spot.takes("w2", Self::w2_bytes(self.inner), 16))?;
        self.feed_write.map_or(Ok(()), |spot| spot.takes("feed_write", Self::feed_write_bytes(), 16))?;
        self.feed_keep.map_or(Ok(()), |spot| spot.takes("feed_keep", Self::feed_keep_bytes(), 16))?;
        self.shares.map_or(Ok(()), |spot| spot.takes("shares", Self::shares_bytes(self.rows), 16))?;
        self.shares_norm.map_or(Ok(()), |spot| spot.takes("shares_norm", Self::shares_norm_bytes(), 16))?;
        self.up.map_or(Ok(()), |spot| spot.takes("up", Self::up_bytes(), 16))?;
        self.next_read.takes("next_read", Self::next_read_bytes(), 16)?;
        self.next_norm.takes("next_norm", Self::next_norm_bytes(), 16)?;
        self.short_read.map_or(Ok(()), |spot| spot.takes("short_read", Self::short_read_bytes(), 16))?;
        self.short_norm.map_or(Ok(()), |spot| spot.takes("short_norm", Self::short_norm_bytes(), 16))?;
        self.gate.map_or(Ok(()), |spot| spot.takes("gate", Self::gate_bytes(), 16))?;
        self.bias.map_or(Ok(()), |spot| spot.takes("bias", Self::bias_bytes(), 4))?;
        self.down.map_or(Ok(()), |spot| spot.takes("down", Self::down_bytes(), 16))?;
        self.project.map_or(Ok(()), |spot| spot.takes("project", Self::project_bytes(), 16))?;
        self.projected.map_or(Ok(()), |spot| spot.takes("projected", Self::projected_bytes(self.rows), 16))?;
        self.fed.map_or(Ok(()), |spot| spot.takes("fed", Self::fed_bytes(self.own), 16))?;
        self.fed_sizes.map_or(Ok(()), |spot| spot.takes("fed_sizes", Self::fed_sizes_bytes(self.own), 16))?;
        self.hidden.map_or(Ok(()), |spot| spot.takes("hidden", Self::hidden_bytes(self.own, self.inner), 16))?;
        self.summed.map_or(Ok(()), |spot| spot.takes("summed", Self::summed_bytes(self.own), 16))?;
        self.shortcut.map_or(Ok(()), |spot| spot.takes("shortcut", Self::shortcut_bytes(self.own), 16))?;
        self.short_sizes.map_or(Ok(()), |spot| spot.takes("short_sizes", Self::short_sizes_bytes(self.own), 16))?;
        self.logits.map_or(Ok(()), |spot| spot.takes("logits", Self::logits_bytes(self.own), 16))?;
        self.seen0.map_or(Ok(()), |spot| spot.takes("seen0", Self::seen0_bytes(self.rows), 16))?;
        self.seen1.map_or(Ok(()), |spot| spot.takes("seen1", Self::seen1_bytes(self.rows), 16))?;
        self.seen2.map_or(Ok(()), |spot| spot.takes("seen2", Self::seen2_bytes(self.rows), 16))?;
        self.seen3.map_or(Ok(()), |spot| spot.takes("seen3", Self::seen3_bytes(self.rows), 16))?;
        self.sizes0.map_or(Ok(()), |spot| spot.takes("sizes0", Self::sizes0_bytes(self.rows), 16))?;
        self.sizes1.map_or(Ok(()), |spot| spot.takes("sizes1", Self::sizes1_bytes(self.rows), 16))?;
        self.sizes2.map_or(Ok(()), |spot| spot.takes("sizes2", Self::sizes2_bytes(self.rows), 16))?;
        self.sizes3.map_or(Ok(()), |spot| spot.takes("sizes3", Self::sizes3_bytes(self.rows), 16))?;
        self.latent0.map_or(Ok(()), |spot| spot.takes("latent0", Self::latent0_bytes(self.rows), 16))?;
        self.latent1.map_or(Ok(()), |spot| spot.takes("latent1", Self::latent1_bytes(self.rows), 16))?;
        self.latent2.map_or(Ok(()), |spot| spot.takes("latent2", Self::latent2_bytes(self.rows), 16))?;
        self.latent3.map_or(Ok(()), |spot| spot.takes("latent3", Self::latent3_bytes(self.rows), 16))?;
        self.ids0.map_or(Ok(()), |spot| spot.takes("ids0", Self::ids0_bytes(self.rows), 8))?;
        self.ids1.map_or(Ok(()), |spot| spot.takes("ids1", Self::ids1_bytes(self.rows), 8))?;
        self.ids2.map_or(Ok(()), |spot| spot.takes("ids2", Self::ids2_bytes(self.rows), 8))?;
        self.ids3.map_or(Ok(()), |spot| spot.takes("ids3", Self::ids3_bytes(self.rows), 8))?;
        self.gains0.map_or(Ok(()), |spot| spot.takes("gains0", Self::gains0_bytes(self.rows), 8))?;
        self.gains1.map_or(Ok(()), |spot| spot.takes("gains1", Self::gains1_bytes(self.rows), 8))?;
        self.gains2.map_or(Ok(()), |spot| spot.takes("gains2", Self::gains2_bytes(self.rows), 8))?;
        self.gains3.map_or(Ok(()), |spot| spot.takes("gains3", Self::gains3_bytes(self.rows), 8))?;
        self.desk0.map_or(Ok(()), |spot| spot.takes("desk0", Self::desk0_bytes(), 16))?;
        self.desk1.map_or(Ok(()), |spot| spot.takes("desk1", Self::desk1_bytes(), 16))?;
        self.desk2.map_or(Ok(()), |spot| spot.takes("desk2", Self::desk2_bytes(), 16))?;
        self.desk3.map_or(Ok(()), |spot| spot.takes("desk3", Self::desk3_bytes(), 16))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            self.box0.map(|spot| (Use::InOut, "box0", spot.first(Self::box0_bytes(self.cards, self.stride)))),
            self.box1.map(|spot| (Use::InOut, "box1", spot.first(Self::box1_bytes(self.cards, self.stride)))),
            self.box2.map(|spot| (Use::InOut, "box2", spot.first(Self::box2_bytes(self.cards, self.stride)))),
            self.box3.map(|spot| (Use::InOut, "box3", spot.first(Self::box3_bytes(self.cards, self.stride)))),
            Some((Use::In, "mixed", self.mixed.first(Self::mixed_bytes(self.own, self.heads)))),
            self.out.map(|spot| (Use::In, "out", spot.first(Self::out_bytes(self.heads)))),
            self.write.map(|spot| (Use::In, "write", spot.first(Self::write_bytes()))),
            self.keep.map(|spot| (Use::In, "keep", spot.first(Self::keep_bytes()))),
            self.streams.map(|spot| (Use::InOut, "streams", spot.first(Self::streams_bytes(self.own)))),
            self.begun.map(|spot| (Use::Out, "begun", spot.first(Self::begun_bytes(self.own)))),
            self.feed_read.map(|spot| (Use::In, "feed_read", spot.first(Self::feed_read_bytes()))),
            self.feed_norm.map(|spot| (Use::In, "feed_norm", spot.first(Self::feed_norm_bytes()))),
            self.w1.map(|spot| (Use::In, "w1", spot.first(Self::w1_bytes(self.inner)))),
            self.w2.map(|spot| (Use::In, "w2", spot.first(Self::w2_bytes(self.inner)))),
            self.feed_write.map(|spot| (Use::In, "feed_write", spot.first(Self::feed_write_bytes()))),
            self.feed_keep.map(|spot| (Use::In, "feed_keep", spot.first(Self::feed_keep_bytes()))),
            self.shares.map(|spot| (Use::In, "shares", spot.first(Self::shares_bytes(self.rows)))),
            self.shares_norm.map(|spot| (Use::In, "shares_norm", spot.first(Self::shares_norm_bytes()))),
            self.up.map(|spot| (Use::In, "up", spot.first(Self::up_bytes()))),
            Some((Use::In, "next_read", self.next_read.first(Self::next_read_bytes()))),
            Some((Use::In, "next_norm", self.next_norm.first(Self::next_norm_bytes()))),
            self.short_read.map(|spot| (Use::In, "short_read", spot.first(Self::short_read_bytes()))),
            self.short_norm.map(|spot| (Use::In, "short_norm", spot.first(Self::short_norm_bytes()))),
            self.gate.map(|spot| (Use::In, "gate", spot.first(Self::gate_bytes()))),
            self.bias.map(|spot| (Use::In, "bias", spot.first(Self::bias_bytes()))),
            self.down.map(|spot| (Use::In, "down", spot.first(Self::down_bytes()))),
            self.project.map(|spot| (Use::In, "project", spot.first(Self::project_bytes()))),
            self.projected.map(|spot| (Use::Out, "projected", spot.first(Self::projected_bytes(self.rows)))),
            self.fed.map(|spot| (Use::Work, "fed", spot.first(Self::fed_bytes(self.own)))),
            self.fed_sizes.map(|spot| (Use::Work, "fed_sizes", spot.first(Self::fed_sizes_bytes(self.own)))),
            self.hidden.map(|spot| (Use::Work, "hidden", spot.first(Self::hidden_bytes(self.own, self.inner)))),
            self.summed.map(|spot| (Use::Work, "summed", spot.first(Self::summed_bytes(self.own)))),
            self.shortcut.map(|spot| (Use::Work, "shortcut", spot.first(Self::shortcut_bytes(self.own)))),
            self.short_sizes.map(|spot| (Use::Work, "short_sizes", spot.first(Self::short_sizes_bytes(self.own)))),
            self.logits.map(|spot| (Use::Work, "logits", spot.first(Self::logits_bytes(self.own)))),
            self.seen0.map(|spot| (Use::InOut, "seen0", spot.first(Self::seen0_bytes(self.rows)))),
            self.seen1.map(|spot| (Use::InOut, "seen1", spot.first(Self::seen1_bytes(self.rows)))),
            self.seen2.map(|spot| (Use::InOut, "seen2", spot.first(Self::seen2_bytes(self.rows)))),
            self.seen3.map(|spot| (Use::InOut, "seen3", spot.first(Self::seen3_bytes(self.rows)))),
            self.sizes0.map(|spot| (Use::InOut, "sizes0", spot.first(Self::sizes0_bytes(self.rows)))),
            self.sizes1.map(|spot| (Use::InOut, "sizes1", spot.first(Self::sizes1_bytes(self.rows)))),
            self.sizes2.map(|spot| (Use::InOut, "sizes2", spot.first(Self::sizes2_bytes(self.rows)))),
            self.sizes3.map(|spot| (Use::InOut, "sizes3", spot.first(Self::sizes3_bytes(self.rows)))),
            self.latent0.map(|spot| (Use::InOut, "latent0", spot.first(Self::latent0_bytes(self.rows)))),
            self.latent1.map(|spot| (Use::InOut, "latent1", spot.first(Self::latent1_bytes(self.rows)))),
            self.latent2.map(|spot| (Use::InOut, "latent2", spot.first(Self::latent2_bytes(self.rows)))),
            self.latent3.map(|spot| (Use::InOut, "latent3", spot.first(Self::latent3_bytes(self.rows)))),
            self.ids0.map(|spot| (Use::InOut, "ids0", spot.first(Self::ids0_bytes(self.rows)))),
            self.ids1.map(|spot| (Use::InOut, "ids1", spot.first(Self::ids1_bytes(self.rows)))),
            self.ids2.map(|spot| (Use::InOut, "ids2", spot.first(Self::ids2_bytes(self.rows)))),
            self.ids3.map(|spot| (Use::InOut, "ids3", spot.first(Self::ids3_bytes(self.rows)))),
            self.gains0.map(|spot| (Use::InOut, "gains0", spot.first(Self::gains0_bytes(self.rows)))),
            self.gains1.map(|spot| (Use::InOut, "gains1", spot.first(Self::gains1_bytes(self.rows)))),
            self.gains2.map(|spot| (Use::InOut, "gains2", spot.first(Self::gains2_bytes(self.rows)))),
            self.gains3.map(|spot| (Use::InOut, "gains3", spot.first(Self::gains3_bytes(self.rows)))),
            self.desk0.map(|spot| (Use::InOut, "desk0", spot.first(Self::desk0_bytes()))),
            self.desk1.map(|spot| (Use::InOut, "desk1", spot.first(Self::desk1_bytes()))),
            self.desk2.map(|spot| (Use::InOut, "desk2", spot.first(Self::desk2_bytes()))),
            self.desk3.map(|spot| (Use::InOut, "desk3", spot.first(Self::desk3_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawNanoBetween> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawNanoBetween {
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
            blocks: self.blocks,
            heads: self.heads,
            inner: self.inner,
            mixed: ground.address(self.mixed)?,
            out: self.out.map_or(Ok(0), |spot| ground.address(spot))?,
            write: self.write.map_or(Ok(0), |spot| ground.address(spot))?,
            keep: self.keep.map_or(Ok(0), |spot| ground.address(spot))?,
            streams: self.streams.map_or(Ok(0), |spot| ground.address(spot))?,
            begun: self.begun.map_or(Ok(0), |spot| ground.address(spot))?,
            feed_read: self.feed_read.map_or(Ok(0), |spot| ground.address(spot))?,
            feed_norm: self.feed_norm.map_or(Ok(0), |spot| ground.address(spot))?,
            w1: self.w1.map_or(Ok(0), |spot| ground.address(spot))?,
            w2: self.w2.map_or(Ok(0), |spot| ground.address(spot))?,
            feed_write: self.feed_write.map_or(Ok(0), |spot| ground.address(spot))?,
            feed_keep: self.feed_keep.map_or(Ok(0), |spot| ground.address(spot))?,
            shares: self.shares.map_or(Ok(0), |spot| ground.address(spot))?,
            shares_norm: self.shares_norm.map_or(Ok(0), |spot| ground.address(spot))?,
            up: self.up.map_or(Ok(0), |spot| ground.address(spot))?,
            next_read: ground.address(self.next_read)?,
            next_norm: ground.address(self.next_norm)?,
            short_read: self.short_read.map_or(Ok(0), |spot| ground.address(spot))?,
            short_norm: self.short_norm.map_or(Ok(0), |spot| ground.address(spot))?,
            gate: self.gate.map_or(Ok(0), |spot| ground.address(spot))?,
            bias: self.bias.map_or(Ok(0), |spot| ground.address(spot))?,
            down: self.down.map_or(Ok(0), |spot| ground.address(spot))?,
            project: self.project.map_or(Ok(0), |spot| ground.address(spot))?,
            projected: self.projected.map_or(Ok(0), |spot| ground.address(spot))?,
            fed: self.fed.map_or(Ok(0), |spot| ground.address(spot))?,
            fed_sizes: self.fed_sizes.map_or(Ok(0), |spot| ground.address(spot))?,
            hidden: self.hidden.map_or(Ok(0), |spot| ground.address(spot))?,
            summed: self.summed.map_or(Ok(0), |spot| ground.address(spot))?,
            shortcut: self.shortcut.map_or(Ok(0), |spot| ground.address(spot))?,
            short_sizes: self.short_sizes.map_or(Ok(0), |spot| ground.address(spot))?,
            logits: self.logits.map_or(Ok(0), |spot| ground.address(spot))?,
            seen0: self.seen0.map_or(Ok(0), |spot| ground.address(spot))?,
            seen1: self.seen1.map_or(Ok(0), |spot| ground.address(spot))?,
            seen2: self.seen2.map_or(Ok(0), |spot| ground.address(spot))?,
            seen3: self.seen3.map_or(Ok(0), |spot| ground.address(spot))?,
            sizes0: self.sizes0.map_or(Ok(0), |spot| ground.address(spot))?,
            sizes1: self.sizes1.map_or(Ok(0), |spot| ground.address(spot))?,
            sizes2: self.sizes2.map_or(Ok(0), |spot| ground.address(spot))?,
            sizes3: self.sizes3.map_or(Ok(0), |spot| ground.address(spot))?,
            latent0: self.latent0.map_or(Ok(0), |spot| ground.address(spot))?,
            latent1: self.latent1.map_or(Ok(0), |spot| ground.address(spot))?,
            latent2: self.latent2.map_or(Ok(0), |spot| ground.address(spot))?,
            latent3: self.latent3.map_or(Ok(0), |spot| ground.address(spot))?,
            ids0: self.ids0.map_or(Ok(0), |spot| ground.address(spot))?,
            ids1: self.ids1.map_or(Ok(0), |spot| ground.address(spot))?,
            ids2: self.ids2.map_or(Ok(0), |spot| ground.address(spot))?,
            ids3: self.ids3.map_or(Ok(0), |spot| ground.address(spot))?,
            gains0: self.gains0.map_or(Ok(0), |spot| ground.address(spot))?,
            gains1: self.gains1.map_or(Ok(0), |spot| ground.address(spot))?,
            gains2: self.gains2.map_or(Ok(0), |spot| ground.address(spot))?,
            gains3: self.gains3.map_or(Ok(0), |spot| ground.address(spot))?,
            desk0: self.desk0.map_or(Ok(0), |spot| ground.address(spot))?,
            desk1: self.desk1.map_or(Ok(0), |spot| ground.address(spot))?,
            desk2: self.desk2.map_or(Ok(0), |spot| ground.address(spot))?,
            desk3: self.desk3.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.nano_between)(&raw, queue) }, of.why)
    }
}

/// The numbers of a long pass's words go to the cards that keep their rows, once all cards are through with the pass before
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NanoWords {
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
    /// 1..=65536. of the words' table on a card
    pub entries: i32,
    /// read: i32 [rows], at a multiple of 4
    pub tokens: Spot,
    /// read: half [entries][3072], at a multiple of 16
    pub shard: Spot,
    /// read and written: half [up(rows, 4) / 4][3072], at a multiple of 16
    pub mixed0: Spot,
    /// read and written: half [up(rows, 4) / 4][3072], at a multiple of 16
    pub mixed1: Spot,
    /// read and written: half [up(rows, 4) / 4][3072], at a multiple of 16
    pub mixed2: Spot,
    /// read and written: half [up(rows, 4) / 4][3072], at a multiple of 16
    pub mixed3: Spot,
}

#[repr(C)]
pub(crate) struct RawNanoWords {
    rank: i32,
    cards: i32,
    stride: i32,
    box0: u64,
    box1: u64,
    box2: u64,
    box3: u64,
    rows: i32,
    entries: i32,
    tokens: u64,
    shard: u64,
    mixed0: u64,
    mixed1: u64,
    mixed2: u64,
    mixed3: u64,
}
const _: () = assert!(size_of::<RawNanoWords>() == 104 && std::mem::offset_of!(RawNanoWords, mixed3) == 96);

impl NanoWords {
    pub const NAME: &'static str = "state_nano_words";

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

    /// So many bytes `tokens` has; none if the numbers make no size.
    pub fn tokens_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `shard` has; none if the numbers make no size.
    pub fn shard_bytes(entries: i32) -> Option<u64> {
        bytes(16, &[whole(entries), whole(3072)])
    }

    /// So many bytes `mixed0` has; none if the numbers make no size.
    pub fn mixed0_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[over(up(whole(rows), whole(4)), whole(4)), whole(3072)])
    }

    /// So many bytes `mixed1` has; none if the numbers make no size.
    pub fn mixed1_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[over(up(whole(rows), whole(4)), whole(4)), whole(3072)])
    }

    /// So many bytes `mixed2` has; none if the numbers make no size.
    pub fn mixed2_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[over(up(whole(rows), whole(4)), whole(4)), whole(3072)])
    }

    /// So many bytes `mixed3` has; none if the numbers make no size.
    pub fn mixed3_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[over(up(whole(rows), whole(4)), whole(4)), whole(3072)])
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
        range("entries", &[self.entries], 1..=65536)?;
        self.tokens.takes("tokens", Self::tokens_bytes(self.rows), 4)?;
        self.shard.takes("shard", Self::shard_bytes(self.entries), 16)?;
        self.mixed0.takes("mixed0", Self::mixed0_bytes(self.rows), 16)?;
        self.mixed1.takes("mixed1", Self::mixed1_bytes(self.rows), 16)?;
        self.mixed2.takes("mixed2", Self::mixed2_bytes(self.rows), 16)?;
        self.mixed3.takes("mixed3", Self::mixed3_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "box0", self.box0.first(Self::box0_bytes(self.cards, self.stride))),
            (Use::InOut, "box1", self.box1.first(Self::box1_bytes(self.cards, self.stride))),
            (Use::InOut, "box2", self.box2.first(Self::box2_bytes(self.cards, self.stride))),
            (Use::InOut, "box3", self.box3.first(Self::box3_bytes(self.cards, self.stride))),
            (Use::In, "tokens", self.tokens.first(Self::tokens_bytes(self.rows))),
            (Use::In, "shard", self.shard.first(Self::shard_bytes(self.entries))),
            (Use::InOut, "mixed0", self.mixed0.first(Self::mixed0_bytes(self.rows))),
            (Use::InOut, "mixed1", self.mixed1.first(Self::mixed1_bytes(self.rows))),
            (Use::InOut, "mixed2", self.mixed2.first(Self::mixed2_bytes(self.rows))),
            (Use::InOut, "mixed3", self.mixed3.first(Self::mixed3_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawNanoWords> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawNanoWords {
            rank: self.rank,
            cards: self.cards,
            stride: self.stride,
            box0: ground.address(self.box0)?,
            box1: ground.address(self.box1)?,
            box2: ground.address(self.box2)?,
            box3: ground.address(self.box3)?,
            rows: self.rows,
            entries: self.entries,
            tokens: ground.address(self.tokens)?,
            shard: ground.address(self.shard)?,
            mixed0: ground.address(self.mixed0)?,
            mixed1: ground.address(self.mixed1)?,
            mixed2: ground.address(self.mixed2)?,
            mixed3: ground.address(self.mixed3)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.nano_words)(&raw, queue) }, of.why)
    }
}

/// The last read of a long pass, after its norm, of all rows on every card
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NanoFinal {
    /// 0..=3
    pub rank: i32,
    /// 1..=4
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
    /// 65..=4096
    pub rows: i32,
    /// 0..=4095
    pub first: i32,
    /// 1..=1024
    pub own: i32,
    /// read: f32 [rows][32], at a multiple of 16
    pub sizes: Spot,
    /// read and written: half [rows][3072], at a multiple of 16; may be missing
    pub seen0: Option<Spot>,
    /// read and written: half [rows][3072], at a multiple of 16; may be missing
    pub seen1: Option<Spot>,
    /// read and written: half [rows][3072], at a multiple of 16; may be missing
    pub seen2: Option<Spot>,
    /// read and written: half [rows][3072], at a multiple of 16; may be missing
    pub seen3: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawNanoFinal {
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
    sizes: u64,
    seen0: u64,
    seen1: u64,
    seen2: u64,
    seen3: u64,
}
const _: () = assert!(size_of::<RawNanoFinal>() == 104 && std::mem::offset_of!(RawNanoFinal, seen3) == 96);

impl NanoFinal {
    pub const NAME: &'static str = "state_nano_final";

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

    /// So many bytes `sizes` has; none if the numbers make no size.
    pub fn sizes_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(32)])
    }

    /// So many bytes `seen0` has; none if the numbers make no size.
    pub fn seen0_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(3072)])
    }

    /// So many bytes `seen1` has; none if the numbers make no size.
    pub fn seen1_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(3072)])
    }

    /// So many bytes `seen2` has; none if the numbers make no size.
    pub fn seen2_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(3072)])
    }

    /// So many bytes `seen3` has; none if the numbers make no size.
    pub fn seen3_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(3072)])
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
        range("first", &[self.first], 0..=4095)?;
        range("own", &[self.own], 1..=1024)?;
        self.sizes.takes("sizes", Self::sizes_bytes(self.rows), 16)?;
        self.seen0.map_or(Ok(()), |spot| spot.takes("seen0", Self::seen0_bytes(self.rows), 16))?;
        self.seen1.map_or(Ok(()), |spot| spot.takes("seen1", Self::seen1_bytes(self.rows), 16))?;
        self.seen2.map_or(Ok(()), |spot| spot.takes("seen2", Self::seen2_bytes(self.rows), 16))?;
        self.seen3.map_or(Ok(()), |spot| spot.takes("seen3", Self::seen3_bytes(self.rows), 16))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            self.box0.map(|spot| (Use::InOut, "box0", spot.first(Self::box0_bytes(self.cards, self.stride)))),
            self.box1.map(|spot| (Use::InOut, "box1", spot.first(Self::box1_bytes(self.cards, self.stride)))),
            self.box2.map(|spot| (Use::InOut, "box2", spot.first(Self::box2_bytes(self.cards, self.stride)))),
            self.box3.map(|spot| (Use::InOut, "box3", spot.first(Self::box3_bytes(self.cards, self.stride)))),
            Some((Use::In, "sizes", self.sizes.first(Self::sizes_bytes(self.rows)))),
            self.seen0.map(|spot| (Use::InOut, "seen0", spot.first(Self::seen0_bytes(self.rows)))),
            self.seen1.map(|spot| (Use::InOut, "seen1", spot.first(Self::seen1_bytes(self.rows)))),
            self.seen2.map(|spot| (Use::InOut, "seen2", spot.first(Self::seen2_bytes(self.rows)))),
            self.seen3.map(|spot| (Use::InOut, "seen3", spot.first(Self::seen3_bytes(self.rows)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawNanoFinal> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawNanoFinal {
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
            sizes: ground.address(self.sizes)?,
            seen0: self.seen0.map_or(Ok(0), |spot| ground.address(spot))?,
            seen1: self.seen1.map_or(Ok(0), |spot| ground.address(spot))?,
            seen2: self.seen2.map_or(Ok(0), |spot| ground.address(spot))?,
            seen3: self.seen3.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.nano_final)(&raw, queue) }, of.why)
    }
}

/// Gather four normalized quarters for the next Nano mixer
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NanoReadShare {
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
    /// read: half [rows / 4][3072], at a multiple of 16
    pub input: Spot,
    /// written: half [rows][3072], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawNanoReadShare {
    rank: i32,
    cards: i32,
    stride: i32,
    box0: u64,
    box1: u64,
    box2: u64,
    box3: u64,
    rows: i32,
    input: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawNanoReadShare>() == 72 && std::mem::offset_of!(RawNanoReadShare, output) == 64);

impl NanoReadShare {
    pub const NAME: &'static str = "state_nano_read_share";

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
        bytes(16, &[over(whole(rows), whole(4)), whole(3072)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(3072)])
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
        self.input.takes("input", Self::input_bytes(self.rows), 16)?;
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
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawNanoReadShare> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawNanoReadShare {
            rank: self.rank,
            cards: self.cards,
            stride: self.stride,
            box0: ground.address(self.box0)?,
            box1: ground.address(self.box1)?,
            box2: ground.address(self.box2)?,
            box3: ground.address(self.box3)?,
            rows: self.rows,
            input: ground.address(self.input)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.nano_read_share)(&raw, queue) }, of.why)
    }
}

/// TP4 ordered expert sum, norm and up projection kept on the owning rank
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NanoReadUp {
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
    /// read: half [rows][768], at a multiple of 16
    pub input: Spot,
    /// read: half [768], at a multiple of 16
    pub norm: Spot,
    /// read: half [3072][768], at a multiple of 16
    pub matrix: Spot,
    /// work space: half [rows][768], at a multiple of 16
    pub mid: Spot,
    /// written: half [rows / 4][3072], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawNanoReadUp {
    rank: i32,
    cards: i32,
    stride: i32,
    box0: u64,
    box1: u64,
    box2: u64,
    box3: u64,
    rows: i32,
    input: u64,
    norm: u64,
    matrix: u64,
    mid: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawNanoReadUp>() == 96 && std::mem::offset_of!(RawNanoReadUp, output) == 88);

impl NanoReadUp {
    pub const NAME: &'static str = "state_nano_read_up";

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
        bytes(16, &[over(whole(rows), whole(4)), whole(3072)])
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
        self.input.takes("input", Self::input_bytes(self.rows), 16)?;
        self.norm.takes("norm", Self::norm_bytes(), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        self.mid.takes("mid", Self::mid_bytes(self.rows), 16)?;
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
            (Use::In, "norm", self.norm.first(Self::norm_bytes())),
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes())),
            (Use::Work, "mid", self.mid.first(Self::mid_bytes(self.rows))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawNanoReadUp> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawNanoReadUp {
            rank: self.rank,
            cards: self.cards,
            stride: self.stride,
            box0: ground.address(self.box0)?,
            box1: ground.address(self.box1)?,
            box2: ground.address(self.box2)?,
            box3: ground.address(self.box3)?,
            rows: self.rows,
            input: ground.address(self.input)?,
            norm: ground.address(self.norm)?,
            matrix: ground.address(self.matrix)?,
            mid: ground.address(self.mid)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.nano_read_up)(&raw, queue) }, of.why)
    }
}

/// TP4 whole output projection by row quarters and three-stream update
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NanoReadRows {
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
    /// 512..=4096. whole 128-row tiles per rank
    pub rows: i32,
    /// 384..=3072. one rank's width
    pub width: i32,
    /// read: half [rows][width], at a multiple of 16. mixer columns or full FFN rows of this rank
    pub input: Spot,
    /// read: half [3072][4 * width], at a multiple of 16
    pub matrix: Spot,
    /// work space: half [rows][width], at a multiple of 16; may be missing. mixers gather four sets of columns
    pub heads: Option<Spot>,
    /// work space: half [rows / 4][3072], at a multiple of 16
    pub partial: Spot,
    /// read and written: half [rows][3][3072], at a multiple of 16
    pub wide: Spot,
    /// read: half [3], at a multiple of 16
    pub write: Spot,
    /// read: half [3], at a multiple of 16
    pub retention: Spot,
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
pub(crate) struct RawNanoReadRows {
    rank: i32,
    cards: i32,
    stride: i32,
    box0: u64,
    box1: u64,
    box2: u64,
    box3: u64,
    rows: i32,
    width: i32,
    input: u64,
    matrix: u64,
    heads: u64,
    partial: u64,
    wide: u64,
    write: u64,
    retention: u64,
    routed: u64,
    read: u64,
    norm: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawNanoReadRows>() == 144 && std::mem::offset_of!(RawNanoReadRows, output) == 136);

impl NanoReadRows {
    pub const NAME: &'static str = "state_nano_read_rows";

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
    pub fn input_bytes(rows: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(width)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes(width: i32) -> Option<u64> {
        bytes(16, &[whole(3072), times(whole(4), whole(width))])
    }

    /// So many bytes `heads` has; none if the numbers make no size.
    pub fn heads_bytes(rows: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(width)])
    }

    /// So many bytes `partial` has; none if the numbers make no size.
    pub fn partial_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[over(whole(rows), whole(4)), whole(3072)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(3), whole(3072)])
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
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 4..=4)?;
        range("stride", &[self.stride], 16..=1073741824)?;
        self.box0.takes("box0", Self::box0_bytes(self.cards, self.stride), 16)?;
        self.box1.takes("box1", Self::box1_bytes(self.cards, self.stride), 16)?;
        self.box2.takes("box2", Self::box2_bytes(self.cards, self.stride), 16)?;
        self.box3.takes("box3", Self::box3_bytes(self.cards, self.stride), 16)?;
        range("rows", &[self.rows], 512..=4096)?;
        range("width", &[self.width], 384..=3072)?;
        self.input.takes("input", Self::input_bytes(self.rows, self.width), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(self.width), 16)?;
        self.heads.map_or(Ok(()), |spot| spot.takes("heads", Self::heads_bytes(self.rows, self.width), 16))?;
        self.partial.takes("partial", Self::partial_bytes(self.rows), 16)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 16)?;
        self.write.takes("write", Self::write_bytes(), 16)?;
        self.retention.takes("retention", Self::retention_bytes(), 16)?;
        self.routed.map_or(Ok(()), |spot| spot.takes("routed", Self::routed_bytes(self.rows), 16))?;
        self.read.map_or(Ok(()), |spot| spot.takes("read", Self::read_bytes(), 16))?;
        self.norm.map_or(Ok(()), |spot| spot.takes("norm", Self::norm_bytes(), 16))?;
        self.output.map_or(Ok(()), |spot| spot.takes("output", Self::output_bytes(self.rows), 16))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "box0", self.box0.first(Self::box0_bytes(self.cards, self.stride)))),
            Some((Use::InOut, "box1", self.box1.first(Self::box1_bytes(self.cards, self.stride)))),
            Some((Use::InOut, "box2", self.box2.first(Self::box2_bytes(self.cards, self.stride)))),
            Some((Use::InOut, "box3", self.box3.first(Self::box3_bytes(self.cards, self.stride)))),
            Some((Use::In, "input", self.input.first(Self::input_bytes(self.rows, self.width)))),
            Some((Use::In, "matrix", self.matrix.first(Self::matrix_bytes(self.width)))),
            self.heads.map(|spot| (Use::Work, "heads", spot.first(Self::heads_bytes(self.rows, self.width)))),
            Some((Use::Work, "partial", self.partial.first(Self::partial_bytes(self.rows)))),
            Some((Use::InOut, "wide", self.wide.first(Self::wide_bytes(self.rows)))),
            Some((Use::In, "write", self.write.first(Self::write_bytes()))),
            Some((Use::In, "retention", self.retention.first(Self::retention_bytes()))),
            self.routed.map(|spot| (Use::In, "routed", spot.first(Self::routed_bytes(self.rows)))),
            self.read.map(|spot| (Use::In, "read", spot.first(Self::read_bytes()))),
            self.norm.map(|spot| (Use::In, "norm", spot.first(Self::norm_bytes()))),
            self.output.map(|spot| (Use::Out, "output", spot.first(Self::output_bytes(self.rows)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawNanoReadRows> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawNanoReadRows {
            rank: self.rank,
            cards: self.cards,
            stride: self.stride,
            box0: ground.address(self.box0)?,
            box1: ground.address(self.box1)?,
            box2: ground.address(self.box2)?,
            box3: ground.address(self.box3)?,
            rows: self.rows,
            width: self.width,
            input: ground.address(self.input)?,
            matrix: ground.address(self.matrix)?,
            heads: self.heads.map_or(Ok(0), |spot| ground.address(spot))?,
            partial: ground.address(self.partial)?,
            wide: ground.address(self.wide)?,
            write: ground.address(self.write)?,
            retention: ground.address(self.retention)?,
            routed: self.routed.map_or(Ok(0), |spot| ground.address(spot))?,
            read: self.read.map_or(Ok(0), |spot| ground.address(spot))?,
            norm: self.norm.map_or(Ok(0), |spot| ground.address(spot))?,
            output: self.output.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.nano_read_rows)(&raw, queue) }, of.why)
    }
}

/// TP4 prompt projection, reduce-scatter, all-gather and three-stream update
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NanoReadWide {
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
    /// 384..=6144
    pub width: i32,
    /// 3..=3
    pub streams: i32,
    /// read: half [rows][width], at a multiple of 16
    pub input: Spot,
    /// read: half [3072][width], at a multiple of 16
    pub matrix: Spot,
    /// work space: half [rows][3072], at a multiple of 16
    pub partial: Spot,
    /// read and written: half [rows][3][3072], at a multiple of 16
    pub wide: Spot,
    /// read: half [3], at a multiple of 16
    pub write: Spot,
    /// read: half [3], at a multiple of 16
    pub retention: Spot,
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
pub(crate) struct RawNanoReadWide {
    rank: i32,
    cards: i32,
    stride: i32,
    box0: u64,
    box1: u64,
    box2: u64,
    box3: u64,
    rows: i32,
    width: i32,
    streams: i32,
    input: u64,
    matrix: u64,
    partial: u64,
    wide: u64,
    write: u64,
    retention: u64,
    routed: u64,
    read: u64,
    norm: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawNanoReadWide>() == 144 && std::mem::offset_of!(RawNanoReadWide, output) == 136);

impl NanoReadWide {
    pub const NAME: &'static str = "state_nano_read_wide";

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
    pub fn input_bytes(rows: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(width)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes(width: i32) -> Option<u64> {
        bytes(16, &[whole(3072), whole(width)])
    }

    /// So many bytes `partial` has; none if the numbers make no size.
    pub fn partial_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(3072)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(3), whole(3072)])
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
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 4..=4)?;
        range("stride", &[self.stride], 16..=1073741824)?;
        self.box0.takes("box0", Self::box0_bytes(self.cards, self.stride), 16)?;
        self.box1.takes("box1", Self::box1_bytes(self.cards, self.stride), 16)?;
        self.box2.takes("box2", Self::box2_bytes(self.cards, self.stride), 16)?;
        self.box3.takes("box3", Self::box3_bytes(self.cards, self.stride), 16)?;
        range("rows", &[self.rows], 65..=4096)?;
        range("width", &[self.width], 384..=6144)?;
        range("streams", &[self.streams], 3..=3)?;
        self.input.takes("input", Self::input_bytes(self.rows, self.width), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(self.width), 16)?;
        self.partial.takes("partial", Self::partial_bytes(self.rows), 16)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 16)?;
        self.write.takes("write", Self::write_bytes(), 16)?;
        self.retention.takes("retention", Self::retention_bytes(), 16)?;
        self.routed.map_or(Ok(()), |spot| spot.takes("routed", Self::routed_bytes(self.rows), 16))?;
        self.read.map_or(Ok(()), |spot| spot.takes("read", Self::read_bytes(), 16))?;
        self.norm.map_or(Ok(()), |spot| spot.takes("norm", Self::norm_bytes(), 16))?;
        self.output.map_or(Ok(()), |spot| spot.takes("output", Self::output_bytes(self.rows), 16))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "box0", self.box0.first(Self::box0_bytes(self.cards, self.stride)))),
            Some((Use::InOut, "box1", self.box1.first(Self::box1_bytes(self.cards, self.stride)))),
            Some((Use::InOut, "box2", self.box2.first(Self::box2_bytes(self.cards, self.stride)))),
            Some((Use::InOut, "box3", self.box3.first(Self::box3_bytes(self.cards, self.stride)))),
            Some((Use::In, "input", self.input.first(Self::input_bytes(self.rows, self.width)))),
            Some((Use::In, "matrix", self.matrix.first(Self::matrix_bytes(self.width)))),
            Some((Use::Work, "partial", self.partial.first(Self::partial_bytes(self.rows)))),
            Some((Use::InOut, "wide", self.wide.first(Self::wide_bytes(self.rows)))),
            Some((Use::In, "write", self.write.first(Self::write_bytes()))),
            Some((Use::In, "retention", self.retention.first(Self::retention_bytes()))),
            self.routed.map(|spot| (Use::In, "routed", spot.first(Self::routed_bytes(self.rows)))),
            self.read.map(|spot| (Use::In, "read", spot.first(Self::read_bytes()))),
            self.norm.map(|spot| (Use::In, "norm", spot.first(Self::norm_bytes()))),
            self.output.map(|spot| (Use::Out, "output", spot.first(Self::output_bytes(self.rows)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawNanoReadWide> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawNanoReadWide {
            rank: self.rank,
            cards: self.cards,
            stride: self.stride,
            box0: ground.address(self.box0)?,
            box1: ground.address(self.box1)?,
            box2: ground.address(self.box2)?,
            box3: ground.address(self.box3)?,
            rows: self.rows,
            width: self.width,
            streams: self.streams,
            input: ground.address(self.input)?,
            matrix: ground.address(self.matrix)?,
            partial: ground.address(self.partial)?,
            wide: ground.address(self.wide)?,
            write: ground.address(self.write)?,
            retention: ground.address(self.retention)?,
            routed: self.routed.map_or(Ok(0), |spot| ground.address(spot))?,
            read: self.read.map_or(Ok(0), |spot| ground.address(spot))?,
            norm: self.norm.map_or(Ok(0), |spot| ground.address(spot))?,
            output: self.output.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.nano_read_wide)(&raw, queue) }, of.why)
    }
}

/// Nano TP4 prompt convolution and chunked GDP for one span
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NanoRead {
    /// 65..=4096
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
    pub output: Spot,
    /// work space: half [rows][4224], at a multiple of 16
    pub conv: Spot,
    /// work space: f32 [rows][6][64], at a multiple of 4
    pub gated: Spot,
    /// work space: half [up(rows, 16) / 16][6][18178], at a multiple of 16
    pub wy: Spot,
}

#[repr(C)]
pub(crate) struct RawNanoRead {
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
    output: u64,
    conv: u64,
    gated: u64,
    wy: u64,
}
const _: () = assert!(size_of::<RawNanoRead>() == 104 && std::mem::offset_of!(RawNanoRead, wy) == 96);

impl NanoRead {
    pub const NAME: &'static str = "state_nano_read";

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

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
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

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 65..=4096)?;
        range("slots", &[self.slots], 1..=24)?;
        self.banked.takes("banked", Self::banked_bytes(), 4)?;
        self.projected.takes("projected", Self::projected_bytes(self.rows), 16)?;
        self.taps.takes("taps", Self::taps_bytes(), 16)?;
        self.decay.takes("decay", Self::decay_bytes(), 16)?;
        self.bias.takes("bias", Self::bias_bytes(), 16)?;
        self.norm.takes("norm", Self::norm_bytes(), 16)?;
        self.tail.takes("tail", Self::tail_bytes(self.slots), 16)?;
        self.state.takes("state", Self::state_bytes(self.slots), 4)?;
        self.output.takes("output", Self::output_bytes(self.rows), 16)?;
        self.conv.takes("conv", Self::conv_bytes(self.rows), 16)?;
        self.gated.takes("gated", Self::gated_bytes(self.rows), 4)?;
        self.wy.takes("wy", Self::wy_bytes(self.rows), 16)?;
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
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
            (Use::Work, "conv", self.conv.first(Self::conv_bytes(self.rows))),
            (Use::Work, "gated", self.gated.first(Self::gated_bytes(self.rows))),
            (Use::Work, "wy", self.wy.first(Self::wy_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawNanoRead> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawNanoRead {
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
            output: ground.address(self.output)?,
            conv: ground.address(self.conv)?,
            gated: ground.address(self.gated)?,
            wy: ground.address(self.wy)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.nano_read)(&raw, queue) }, of.why)
    }
}

/// Depthwise convolution and three successive corrections per head
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gdp {
    /// 1..=4096
    pub rows: i32,
    /// 6..=12
    pub heads: i32,
    /// 1..=24
    pub slots: i32,
    /// 1..=24
    pub groups: i32,
    /// read: i32 [groups][4], at a multiple of 4. first row, length, distinct slot, bank to begin in * 16 + save prompt (0/1)
    pub banked: Spot,
    /// read: half [rows][heads * 772], at a multiple of 16
    pub projected: Spot,
    /// read: half [heads * 704][4], at a multiple of 16
    pub taps: Spot,
    /// read: half [heads], at a multiple of 16. A_log
    pub decay: Spot,
    /// read: half [heads], at a multiple of 16. dt_bias
    pub bias: Spot,
    /// read: half [heads][64], at a multiple of 16
    pub norm: Spot,
    /// read and written: half [slots][10][3][heads * 704], at a multiple of 16
    pub tail: Spot,
    /// read and written: f32 [slots][10][heads][128][64], at a multiple of 4
    pub state: Spot,
    /// written: half [rows][heads][64], at a multiple of 16
    pub output: Spot,
    /// work space: half [rows][heads * 704], at a multiple of 16
    pub conv: Spot,
    /// work space: f32 [rows][heads][64], at a multiple of 4. before weighted RMS
    pub gated: Spot,
}

#[repr(C)]
pub(crate) struct RawGdp {
    rows: i32,
    heads: i32,
    slots: i32,
    groups: i32,
    banked: u64,
    projected: u64,
    taps: u64,
    decay: u64,
    bias: u64,
    norm: u64,
    tail: u64,
    state: u64,
    output: u64,
    conv: u64,
    gated: u64,
}
const _: () = assert!(size_of::<RawGdp>() == 104 && std::mem::offset_of!(RawGdp, gated) == 96);

impl Gdp {
    pub const NAME: &'static str = "state_gdp";

    /// So many bytes `banked` has; none if the numbers make no size.
    pub fn banked_bytes(groups: i32) -> Option<u64> {
        bytes(32, &[whole(groups), whole(4)])
    }

    /// So many bytes `projected` has; none if the numbers make no size.
    pub fn projected_bytes(rows: i32, heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), times(whole(heads), whole(772))])
    }

    /// So many bytes `taps` has; none if the numbers make no size.
    pub fn taps_bytes(heads: i32) -> Option<u64> {
        bytes(16, &[times(whole(heads), whole(704)), whole(4)])
    }

    /// So many bytes `decay` has; none if the numbers make no size.
    pub fn decay_bytes(heads: i32) -> Option<u64> {
        bytes(16, &[whole(heads)])
    }

    /// So many bytes `bias` has; none if the numbers make no size.
    pub fn bias_bytes(heads: i32) -> Option<u64> {
        bytes(16, &[whole(heads)])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes(heads: i32) -> Option<u64> {
        bytes(16, &[whole(heads), whole(64)])
    }

    /// So many bytes `tail` has; none if the numbers make no size.
    pub fn tail_bytes(slots: i32, heads: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(10), whole(3), times(whole(heads), whole(704))])
    }

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes(slots: i32, heads: i32) -> Option<u64> {
        bytes(32, &[whole(slots), whole(10), whole(heads), whole(128), whole(64)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32, heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(heads), whole(64)])
    }

    /// So many bytes `conv` has; none if the numbers make no size.
    pub fn conv_bytes(rows: i32, heads: i32) -> Option<u64> {
        bytes(16, &[whole(rows), times(whole(heads), whole(704))])
    }

    /// So many bytes `gated` has; none if the numbers make no size.
    pub fn gated_bytes(rows: i32, heads: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(heads), whole(64)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4096)?;
        range("heads", &[self.heads], 6..=12)?;
        range("slots", &[self.slots], 1..=24)?;
        range("groups", &[self.groups], 1..=24)?;
        self.banked.takes("banked", Self::banked_bytes(self.groups), 4)?;
        self.projected.takes("projected", Self::projected_bytes(self.rows, self.heads), 16)?;
        self.taps.takes("taps", Self::taps_bytes(self.heads), 16)?;
        self.decay.takes("decay", Self::decay_bytes(self.heads), 16)?;
        self.bias.takes("bias", Self::bias_bytes(self.heads), 16)?;
        self.norm.takes("norm", Self::norm_bytes(self.heads), 16)?;
        self.tail.takes("tail", Self::tail_bytes(self.slots, self.heads), 16)?;
        self.state.takes("state", Self::state_bytes(self.slots, self.heads), 4)?;
        self.output.takes("output", Self::output_bytes(self.rows, self.heads), 16)?;
        self.conv.takes("conv", Self::conv_bytes(self.rows, self.heads), 16)?;
        self.gated.takes("gated", Self::gated_bytes(self.rows, self.heads), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "banked", self.banked.first(Self::banked_bytes(self.groups))),
            (Use::In, "projected", self.projected.first(Self::projected_bytes(self.rows, self.heads))),
            (Use::In, "taps", self.taps.first(Self::taps_bytes(self.heads))),
            (Use::In, "decay", self.decay.first(Self::decay_bytes(self.heads))),
            (Use::In, "bias", self.bias.first(Self::bias_bytes(self.heads))),
            (Use::In, "norm", self.norm.first(Self::norm_bytes(self.heads))),
            (Use::InOut, "tail", self.tail.first(Self::tail_bytes(self.slots, self.heads))),
            (Use::InOut, "state", self.state.first(Self::state_bytes(self.slots, self.heads))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows, self.heads))),
            (Use::Work, "conv", self.conv.first(Self::conv_bytes(self.rows, self.heads))),
            (Use::Work, "gated", self.gated.first(Self::gated_bytes(self.rows, self.heads))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawGdp> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawGdp {
            rows: self.rows,
            heads: self.heads,
            slots: self.slots,
            groups: self.groups,
            banked: ground.address(self.banked)?,
            projected: ground.address(self.projected)?,
            taps: ground.address(self.taps)?,
            decay: ground.address(self.decay)?,
            bias: ground.address(self.bias)?,
            norm: ground.address(self.norm)?,
            tail: ground.address(self.tail)?,
            state: ground.address(self.state)?,
            output: ground.address(self.output)?,
            conv: ground.address(self.conv)?,
            gated: ground.address(self.gated)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.gdp)(&raw, queue) }, of.why)
    }
}

/// Replicate B embedding to four streams and set pre to (1,0,0,0)
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Seed {
    /// 1..=4092
    pub rows: i32,
    /// read: i32 [rows], at a multiple of 4
    pub ids: Spot,
    /// read: u8 [129280][5120][2], at a multiple of 16
    pub table: Spot,
    /// written: f32 [rows][4][5120], at a multiple of 4
    pub wide: Spot,
    /// written: f32 [rows][4], at a multiple of 4
    pub pre: Spot,
    /// written: f32 [rows][20], at a multiple of 4; may be missing. no gains, and a transport that leaves the streams as they are
    pub mix: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawSeed {
    rows: i32,
    ids: u64,
    table: u64,
    wide: u64,
    pre: u64,
    mix: u64,
}
const _: () = assert!(size_of::<RawSeed>() == 48 && std::mem::offset_of!(RawSeed, mix) == 40);

impl Seed {
    pub const NAME: &'static str = "state_seed";

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `table` has; none if the numbers make no size.
    pub fn table_bytes() -> Option<u64> {
        bytes(8, &[whole(129280), whole(5120), whole(2)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(5120)])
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
        range("rows", &[self.rows], 1..=4092)?;
        self.ids.takes("ids", Self::ids_bytes(self.rows), 4)?;
        self.table.takes("table", Self::table_bytes(), 16)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 4)?;
        self.pre.takes("pre", Self::pre_bytes(self.rows), 4)?;
        self.mix.map_or(Ok(()), |spot| spot.takes("mix", Self::mix_bytes(self.rows), 4))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "ids", self.ids.first(Self::ids_bytes(self.rows)))),
            Some((Use::In, "table", self.table.first(Self::table_bytes()))),
            Some((Use::Out, "wide", self.wide.first(Self::wide_bytes(self.rows)))),
            Some((Use::Out, "pre", self.pre.first(Self::pre_bytes(self.rows)))),
            self.mix.map(|spot| (Use::Out, "mix", spot.first(Self::mix_bytes(self.rows)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSeed> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSeed {
            rows: self.rows,
            ids: ground.address(self.ids)?,
            table: ground.address(self.table)?,
            wide: ground.address(self.wide)?,
            pre: ground.address(self.pre)?,
            mix: self.mix.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.seed)(&raw, queue) }, of.why)
    }
}

/// state_seed fused with draft_spark_stamp (following=None) for the drafter's guesses
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SeedStamp {
    /// 1..=6
    pub rows: i32,
    /// read: i32 [rows], at a multiple of 4
    pub ids: Spot,
    /// read: u8 [129280][5120][2], at a multiple of 16
    pub table: Spot,
    /// read: i32 [8], at a multiple of 4
    pub meta: Spot,
    /// written: f32 [rows][4][5120], at a multiple of 4
    pub wide: Spot,
    /// written: f32 [rows][4], at a multiple of 4
    pub pre: Spot,
    /// written: f32 [rows][20], at a multiple of 4
    pub mix: Spot,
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
pub(crate) struct RawSeedStamp {
    rows: i32,
    ids: u64,
    table: u64,
    meta: u64,
    wide: u64,
    pre: u64,
    mix: u64,
    kept: u64,
    positions: u64,
    angles: u64,
    clear: u64,
}
const _: () = assert!(size_of::<RawSeedStamp>() == 88 && std::mem::offset_of!(RawSeedStamp, clear) == 80);

impl SeedStamp {
    pub const NAME: &'static str = "state_seed_stamp";

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `table` has; none if the numbers make no size.
    pub fn table_bytes() -> Option<u64> {
        bytes(8, &[whole(129280), whole(5120), whole(2)])
    }

    /// So many bytes `meta` has; none if the numbers make no size.
    pub fn meta_bytes() -> Option<u64> {
        bytes(32, &[whole(8)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(5120)])
    }

    /// So many bytes `pre` has; none if the numbers make no size.
    pub fn pre_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4)])
    }

    /// So many bytes `mix` has; none if the numbers make no size.
    pub fn mix_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(20)])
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
        range("rows", &[self.rows], 1..=6)?;
        self.ids.takes("ids", Self::ids_bytes(self.rows), 4)?;
        self.table.takes("table", Self::table_bytes(), 16)?;
        self.meta.takes("meta", Self::meta_bytes(), 4)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 4)?;
        self.pre.takes("pre", Self::pre_bytes(self.rows), 4)?;
        self.mix.takes("mix", Self::mix_bytes(self.rows), 4)?;
        self.kept.takes("kept", Self::kept_bytes(), 4)?;
        self.positions.takes("positions", Self::positions_bytes(self.rows), 8)?;
        self.angles.takes("angles", Self::angles_bytes(self.rows), 4)?;
        self.clear.takes("clear", Self::clear_bytes(), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "ids", self.ids.first(Self::ids_bytes(self.rows))),
            (Use::In, "table", self.table.first(Self::table_bytes())),
            (Use::In, "meta", self.meta.first(Self::meta_bytes())),
            (Use::Out, "wide", self.wide.first(Self::wide_bytes(self.rows))),
            (Use::Out, "pre", self.pre.first(Self::pre_bytes(self.rows))),
            (Use::Out, "mix", self.mix.first(Self::mix_bytes(self.rows))),
            (Use::Out, "kept", self.kept.first(Self::kept_bytes())),
            (Use::Out, "positions", self.positions.first(Self::positions_bytes(self.rows))),
            (Use::Out, "angles", self.angles.first(Self::angles_bytes(self.rows))),
            (Use::Out, "clear", self.clear.first(Self::clear_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSeedStamp> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSeedStamp {
            rows: self.rows,
            ids: ground.address(self.ids)?,
            table: ground.address(self.table)?,
            meta: ground.address(self.meta)?,
            wide: ground.address(self.wide)?,
            pre: ground.address(self.pre)?,
            mix: ground.address(self.mix)?,
            kept: ground.address(self.kept)?,
            positions: ground.address(self.positions)?,
            angles: ground.address(self.angles)?,
            clear: ground.address(self.clear)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.seed_stamp)(&raw, queue) }, of.why)
    }
}

/// Multi-chat state_seed_stamp (2..=4 chats, 5 guesses each) in one launch
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SeedStampMany {
    /// 2..=4
    pub chats: i32,
    /// read: u8 [129280][5120][2], at a multiple of 16
    pub table: Spot,
    /// read: i32 [5], at a multiple of 4
    pub ids0: Spot,
    /// read: i32 [5], at a multiple of 4
    pub ids1: Spot,
    /// read: i32 [5], at a multiple of 4; may be missing
    pub ids2: Option<Spot>,
    /// read: i32 [5], at a multiple of 4; may be missing
    pub ids3: Option<Spot>,
    /// read: i32 [8], at a multiple of 4
    pub meta0: Spot,
    /// read: i32 [8], at a multiple of 4
    pub meta1: Spot,
    /// read: i32 [8], at a multiple of 4; may be missing
    pub meta2: Option<Spot>,
    /// read: i32 [8], at a multiple of 4; may be missing
    pub meta3: Option<Spot>,
    /// written: f32 [chats * 5][4][5120], at a multiple of 4
    pub wide: Spot,
    /// written: f32 [chats * 5][4], at a multiple of 4
    pub pre: Spot,
    /// written: f32 [chats * 5][20], at a multiple of 4
    pub mix: Spot,
    /// written: i32 [1], at a multiple of 4
    pub kept0: Spot,
    /// written: i32 [1], at a multiple of 4
    pub kept1: Spot,
    /// written: i32 [1], at a multiple of 4; may be missing
    pub kept2: Option<Spot>,
    /// written: i32 [1], at a multiple of 4; may be missing
    pub kept3: Option<Spot>,
    /// written: u64 [5], at a multiple of 8
    pub positions0: Spot,
    /// written: u64 [5], at a multiple of 8
    pub positions1: Spot,
    /// written: u64 [5], at a multiple of 8; may be missing
    pub positions2: Option<Spot>,
    /// written: u64 [5], at a multiple of 8; may be missing
    pub positions3: Option<Spot>,
    /// written: f32 [5][64], at a multiple of 4
    pub angles0: Spot,
    /// written: f32 [5][64], at a multiple of 4
    pub angles1: Spot,
    /// written: f32 [5][64], at a multiple of 4; may be missing
    pub angles2: Option<Spot>,
    /// written: f32 [5][64], at a multiple of 4; may be missing
    pub angles3: Option<Spot>,
    /// written: i32 [4162], at a multiple of 4
    pub clear0: Spot,
    /// written: i32 [4162], at a multiple of 4
    pub clear1: Spot,
    /// written: i32 [4162], at a multiple of 4; may be missing
    pub clear2: Option<Spot>,
    /// written: i32 [4162], at a multiple of 4; may be missing
    pub clear3: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawSeedStampMany {
    chats: i32,
    table: u64,
    ids0: u64,
    ids1: u64,
    ids2: u64,
    ids3: u64,
    meta0: u64,
    meta1: u64,
    meta2: u64,
    meta3: u64,
    wide: u64,
    pre: u64,
    mix: u64,
    kept0: u64,
    kept1: u64,
    kept2: u64,
    kept3: u64,
    positions0: u64,
    positions1: u64,
    positions2: u64,
    positions3: u64,
    angles0: u64,
    angles1: u64,
    angles2: u64,
    angles3: u64,
    clear0: u64,
    clear1: u64,
    clear2: u64,
    clear3: u64,
}
const _: () = assert!(size_of::<RawSeedStampMany>() == 232 && std::mem::offset_of!(RawSeedStampMany, clear3) == 224);

impl SeedStampMany {
    pub const NAME: &'static str = "state_seed_stamp_many";

    /// So many bytes `table` has; none if the numbers make no size.
    pub fn table_bytes() -> Option<u64> {
        bytes(8, &[whole(129280), whole(5120), whole(2)])
    }

    /// So many bytes `ids0` has; none if the numbers make no size.
    pub fn ids0_bytes() -> Option<u64> {
        bytes(32, &[whole(5)])
    }

    /// So many bytes `ids1` has; none if the numbers make no size.
    pub fn ids1_bytes() -> Option<u64> {
        bytes(32, &[whole(5)])
    }

    /// So many bytes `ids2` has; none if the numbers make no size.
    pub fn ids2_bytes() -> Option<u64> {
        bytes(32, &[whole(5)])
    }

    /// So many bytes `ids3` has; none if the numbers make no size.
    pub fn ids3_bytes() -> Option<u64> {
        bytes(32, &[whole(5)])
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

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(chats: i32) -> Option<u64> {
        bytes(32, &[times(whole(chats), whole(5)), whole(4), whole(5120)])
    }

    /// So many bytes `pre` has; none if the numbers make no size.
    pub fn pre_bytes(chats: i32) -> Option<u64> {
        bytes(32, &[times(whole(chats), whole(5)), whole(4)])
    }

    /// So many bytes `mix` has; none if the numbers make no size.
    pub fn mix_bytes(chats: i32) -> Option<u64> {
        bytes(32, &[times(whole(chats), whole(5)), whole(20)])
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

    /// So many bytes `clear0` has; none if the numbers make no size.
    pub fn clear0_bytes() -> Option<u64> {
        bytes(32, &[whole(4162)])
    }

    /// So many bytes `clear1` has; none if the numbers make no size.
    pub fn clear1_bytes() -> Option<u64> {
        bytes(32, &[whole(4162)])
    }

    /// So many bytes `clear2` has; none if the numbers make no size.
    pub fn clear2_bytes() -> Option<u64> {
        bytes(32, &[whole(4162)])
    }

    /// So many bytes `clear3` has; none if the numbers make no size.
    pub fn clear3_bytes() -> Option<u64> {
        bytes(32, &[whole(4162)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("chats", &[self.chats], 2..=4)?;
        self.table.takes("table", Self::table_bytes(), 16)?;
        self.ids0.takes("ids0", Self::ids0_bytes(), 4)?;
        self.ids1.takes("ids1", Self::ids1_bytes(), 4)?;
        self.ids2.map_or(Ok(()), |spot| spot.takes("ids2", Self::ids2_bytes(), 4))?;
        self.ids3.map_or(Ok(()), |spot| spot.takes("ids3", Self::ids3_bytes(), 4))?;
        self.meta0.takes("meta0", Self::meta0_bytes(), 4)?;
        self.meta1.takes("meta1", Self::meta1_bytes(), 4)?;
        self.meta2.map_or(Ok(()), |spot| spot.takes("meta2", Self::meta2_bytes(), 4))?;
        self.meta3.map_or(Ok(()), |spot| spot.takes("meta3", Self::meta3_bytes(), 4))?;
        self.wide.takes("wide", Self::wide_bytes(self.chats), 4)?;
        self.pre.takes("pre", Self::pre_bytes(self.chats), 4)?;
        self.mix.takes("mix", Self::mix_bytes(self.chats), 4)?;
        self.kept0.takes("kept0", Self::kept0_bytes(), 4)?;
        self.kept1.takes("kept1", Self::kept1_bytes(), 4)?;
        self.kept2.map_or(Ok(()), |spot| spot.takes("kept2", Self::kept2_bytes(), 4))?;
        self.kept3.map_or(Ok(()), |spot| spot.takes("kept3", Self::kept3_bytes(), 4))?;
        self.positions0.takes("positions0", Self::positions0_bytes(), 8)?;
        self.positions1.takes("positions1", Self::positions1_bytes(), 8)?;
        self.positions2.map_or(Ok(()), |spot| spot.takes("positions2", Self::positions2_bytes(), 8))?;
        self.positions3.map_or(Ok(()), |spot| spot.takes("positions3", Self::positions3_bytes(), 8))?;
        self.angles0.takes("angles0", Self::angles0_bytes(), 4)?;
        self.angles1.takes("angles1", Self::angles1_bytes(), 4)?;
        self.angles2.map_or(Ok(()), |spot| spot.takes("angles2", Self::angles2_bytes(), 4))?;
        self.angles3.map_or(Ok(()), |spot| spot.takes("angles3", Self::angles3_bytes(), 4))?;
        self.clear0.takes("clear0", Self::clear0_bytes(), 4)?;
        self.clear1.takes("clear1", Self::clear1_bytes(), 4)?;
        self.clear2.map_or(Ok(()), |spot| spot.takes("clear2", Self::clear2_bytes(), 4))?;
        self.clear3.map_or(Ok(()), |spot| spot.takes("clear3", Self::clear3_bytes(), 4))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "table", self.table.first(Self::table_bytes()))),
            Some((Use::In, "ids0", self.ids0.first(Self::ids0_bytes()))),
            Some((Use::In, "ids1", self.ids1.first(Self::ids1_bytes()))),
            self.ids2.map(|spot| (Use::In, "ids2", spot.first(Self::ids2_bytes()))),
            self.ids3.map(|spot| (Use::In, "ids3", spot.first(Self::ids3_bytes()))),
            Some((Use::In, "meta0", self.meta0.first(Self::meta0_bytes()))),
            Some((Use::In, "meta1", self.meta1.first(Self::meta1_bytes()))),
            self.meta2.map(|spot| (Use::In, "meta2", spot.first(Self::meta2_bytes()))),
            self.meta3.map(|spot| (Use::In, "meta3", spot.first(Self::meta3_bytes()))),
            Some((Use::Out, "wide", self.wide.first(Self::wide_bytes(self.chats)))),
            Some((Use::Out, "pre", self.pre.first(Self::pre_bytes(self.chats)))),
            Some((Use::Out, "mix", self.mix.first(Self::mix_bytes(self.chats)))),
            Some((Use::Out, "kept0", self.kept0.first(Self::kept0_bytes()))),
            Some((Use::Out, "kept1", self.kept1.first(Self::kept1_bytes()))),
            self.kept2.map(|spot| (Use::Out, "kept2", spot.first(Self::kept2_bytes()))),
            self.kept3.map(|spot| (Use::Out, "kept3", spot.first(Self::kept3_bytes()))),
            Some((Use::Out, "positions0", self.positions0.first(Self::positions0_bytes()))),
            Some((Use::Out, "positions1", self.positions1.first(Self::positions1_bytes()))),
            self.positions2.map(|spot| (Use::Out, "positions2", spot.first(Self::positions2_bytes()))),
            self.positions3.map(|spot| (Use::Out, "positions3", spot.first(Self::positions3_bytes()))),
            Some((Use::Out, "angles0", self.angles0.first(Self::angles0_bytes()))),
            Some((Use::Out, "angles1", self.angles1.first(Self::angles1_bytes()))),
            self.angles2.map(|spot| (Use::Out, "angles2", spot.first(Self::angles2_bytes()))),
            self.angles3.map(|spot| (Use::Out, "angles3", spot.first(Self::angles3_bytes()))),
            Some((Use::Out, "clear0", self.clear0.first(Self::clear0_bytes()))),
            Some((Use::Out, "clear1", self.clear1.first(Self::clear1_bytes()))),
            self.clear2.map(|spot| (Use::Out, "clear2", spot.first(Self::clear2_bytes()))),
            self.clear3.map(|spot| (Use::Out, "clear3", spot.first(Self::clear3_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSeedStampMany> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSeedStampMany {
            chats: self.chats,
            table: ground.address(self.table)?,
            ids0: ground.address(self.ids0)?,
            ids1: ground.address(self.ids1)?,
            ids2: self.ids2.map_or(Ok(0), |spot| ground.address(spot))?,
            ids3: self.ids3.map_or(Ok(0), |spot| ground.address(spot))?,
            meta0: ground.address(self.meta0)?,
            meta1: ground.address(self.meta1)?,
            meta2: self.meta2.map_or(Ok(0), |spot| ground.address(spot))?,
            meta3: self.meta3.map_or(Ok(0), |spot| ground.address(spot))?,
            wide: ground.address(self.wide)?,
            pre: ground.address(self.pre)?,
            mix: ground.address(self.mix)?,
            kept0: ground.address(self.kept0)?,
            kept1: ground.address(self.kept1)?,
            kept2: self.kept2.map_or(Ok(0), |spot| ground.address(spot))?,
            kept3: self.kept3.map_or(Ok(0), |spot| ground.address(spot))?,
            positions0: ground.address(self.positions0)?,
            positions1: ground.address(self.positions1)?,
            positions2: self.positions2.map_or(Ok(0), |spot| ground.address(spot))?,
            positions3: self.positions3.map_or(Ok(0), |spot| ground.address(spot))?,
            angles0: ground.address(self.angles0)?,
            angles1: ground.address(self.angles1)?,
            angles2: self.angles2.map_or(Ok(0), |spot| ground.address(spot))?,
            angles3: self.angles3.map_or(Ok(0), |spot| ground.address(spot))?,
            clear0: ground.address(self.clear0)?,
            clear1: ground.address(self.clear1)?,
            clear2: self.clear2.map_or(Ok(0), |spot| ground.address(spot))?,
            clear3: self.clear3.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.seed_stamp_many)(&raw, queue) }, of.why)
    }
}

/// Project 24 scaled rows then add the gated value to each stream
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Engram {
    /// 1..=4092
    pub rows: i32,
    /// 1..=200000000
    pub span: i32,
    /// read: u8 [rows][24][264], at a multiple of 16. each 256 E4M3FN then 8 E8M0
    pub features: Spot,
    /// read: u8 [span], at a multiple of 16. F[25600,6144], B q[4,5120], B k[4,5120]
    pub matrix: Spot,
    /// read and written: f32 [rows][4][5120], at a multiple of 4
    pub wide: Spot,
    /// work space: f32 [rows][25600], at a multiple of 4
    pub temp: Spot,
}

#[repr(C)]
pub(crate) struct RawEngram {
    rows: i32,
    span: i32,
    features: u64,
    matrix: u64,
    wide: u64,
    temp: u64,
}
const _: () = assert!(size_of::<RawEngram>() == 40 && std::mem::offset_of!(RawEngram, temp) == 32);

impl Engram {
    pub const NAME: &'static str = "state_engram";

    /// So many bytes `features` has; none if the numbers make no size.
    pub fn features_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[whole(rows), whole(24), whole(264)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes(span: i32) -> Option<u64> {
        bytes(8, &[whole(span)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(5120)])
    }

    /// So many bytes `temp` has; none if the numbers make no size.
    pub fn temp_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(25600)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4092)?;
        range("span", &[self.span], 1..=200000000)?;
        self.features.takes("features", Self::features_bytes(self.rows), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(self.span), 16)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 4)?;
        self.temp.takes("temp", Self::temp_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "features", self.features.first(Self::features_bytes(self.rows))),
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes(self.span))),
            (Use::InOut, "wide", self.wide.first(Self::wide_bytes(self.rows))),
            (Use::Work, "temp", self.temp.first(Self::temp_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawEngram> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawEngram {
            rows: self.rows,
            span: self.span,
            features: ground.address(self.features)?,
            matrix: ground.address(self.matrix)?,
            wide: ground.address(self.wide)?,
            temp: ground.address(self.temp)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.engram)(&raw, queue) }, of.why)
    }
}

/// The Engram's rows as FP16, rounded once; a missing row is the last one again
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EngramRows {
    /// 1..=6
    pub rows: i32,
    /// read: u8 [rows][24][264], at a multiple of 8
    pub features: Spot,
    /// written: half [6][6144], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawEngramRows {
    rows: i32,
    features: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawEngramRows>() == 24 && std::mem::offset_of!(RawEngramRows, output) == 16);

impl EngramRows {
    pub const NAME: &'static str = "state_engram_rows";

    /// So many bytes `features` has; none if the numbers make no size.
    pub fn features_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[whole(rows), whole(24), whole(264)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes() -> Option<u64> {
        bytes(16, &[whole(6), whole(6144)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=6)?;
        self.features.takes("features", Self::features_bytes(self.rows), 8)?;
        self.output.takes("output", Self::output_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "features", self.features.first(Self::features_bytes(self.rows))),
            (Use::Out, "output", self.output.first(Self::output_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawEngramRows> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawEngramRows {
            rows: self.rows,
            features: ground.address(self.features)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.engram_rows)(&raw, queue) }, of.why)
    }
}

/// Every stream takes the value by as much as its key says
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EngramGate {
    /// 1..=6
    pub rows: i32,
    /// read: half [rows][5][5120], at a multiple of 4. four keys, then the value
    pub vectors: Spot,
    /// read: f32 [4][5120], at a multiple of 8. q times k
    pub weight: Spot,
    /// read and written: f32 [rows][4][5120], at a multiple of 8
    pub wide: Spot,
}

#[repr(C)]
pub(crate) struct RawEngramGate {
    rows: i32,
    vectors: u64,
    weight: u64,
    wide: u64,
}
const _: () = assert!(size_of::<RawEngramGate>() == 32 && std::mem::offset_of!(RawEngramGate, wide) == 24);

impl EngramGate {
    pub const NAME: &'static str = "state_engram_gate";

    /// So many bytes `vectors` has; none if the numbers make no size.
    pub fn vectors_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5), whole(5120)])
    }

    /// So many bytes `weight` has; none if the numbers make no size.
    pub fn weight_bytes() -> Option<u64> {
        bytes(32, &[whole(4), whole(5120)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(5120)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=6)?;
        self.vectors.takes("vectors", Self::vectors_bytes(self.rows), 4)?;
        self.weight.takes("weight", Self::weight_bytes(), 8)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 8)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "vectors", self.vectors.first(Self::vectors_bytes(self.rows))),
            (Use::In, "weight", self.weight.first(Self::weight_bytes())),
            (Use::InOut, "wide", self.wide.first(Self::wide_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawEngramGate> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawEngramGate {
            rows: self.rows,
            vectors: ground.address(self.vectors)?,
            weight: ground.address(self.weight)?,
            wide: ground.address(self.wide)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.engram_gate)(&raw, queue) }, of.why)
    }
}

/// The Engram's rows as FP16 for up to eight rows
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EngramRows8 {
    /// 1..=8
    pub rows: i32,
    /// read: u8 [rows][24][264], at a multiple of 8
    pub features: Spot,
    /// written: half [8][6144], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawEngramRows8 {
    rows: i32,
    features: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawEngramRows8>() == 24 && std::mem::offset_of!(RawEngramRows8, output) == 16);

impl EngramRows8 {
    pub const NAME: &'static str = "state_engram_rows8";

    /// So many bytes `features` has; none if the numbers make no size.
    pub fn features_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[whole(rows), whole(24), whole(264)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes() -> Option<u64> {
        bytes(16, &[whole(8), whole(6144)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=8)?;
        self.features.takes("features", Self::features_bytes(self.rows), 8)?;
        self.output.takes("output", Self::output_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "features", self.features.first(Self::features_bytes(self.rows))),
            (Use::Out, "output", self.output.first(Self::output_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawEngramRows8> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawEngramRows8 {
            rows: self.rows,
            features: ground.address(self.features)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.engram_rows8)(&raw, queue) }, of.why)
    }
}

/// Every stream takes the value by as much as its key says, up to eight rows
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EngramGate8 {
    /// 1..=8
    pub rows: i32,
    /// read: half [rows][5][5120], at a multiple of 4
    pub vectors: Spot,
    /// read: f32 [4][5120], at a multiple of 8
    pub weight: Spot,
    /// read and written: f32 [rows][4][5120], at a multiple of 8
    pub wide: Spot,
}

#[repr(C)]
pub(crate) struct RawEngramGate8 {
    rows: i32,
    vectors: u64,
    weight: u64,
    wide: u64,
}
const _: () = assert!(size_of::<RawEngramGate8>() == 32 && std::mem::offset_of!(RawEngramGate8, wide) == 24);

impl EngramGate8 {
    pub const NAME: &'static str = "state_engram_gate8";

    /// So many bytes `vectors` has; none if the numbers make no size.
    pub fn vectors_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5), whole(5120)])
    }

    /// So many bytes `weight` has; none if the numbers make no size.
    pub fn weight_bytes() -> Option<u64> {
        bytes(32, &[whole(4), whole(5120)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(5120)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=8)?;
        self.vectors.takes("vectors", Self::vectors_bytes(self.rows), 4)?;
        self.weight.takes("weight", Self::weight_bytes(), 8)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 8)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "vectors", self.vectors.first(Self::vectors_bytes(self.rows))),
            (Use::In, "weight", self.weight.first(Self::weight_bytes())),
            (Use::InOut, "wide", self.wide.first(Self::wide_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawEngramGate8> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawEngramGate8 {
            rows: self.rows,
            vectors: ground.address(self.vectors)?,
            weight: ground.address(self.weight)?,
            wide: ground.address(self.wide)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.engram_gate8)(&raw, queue) }, of.why)
    }
}

/// Read with the old pre and compute gains, transport and next pre
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sinkhorn {
    /// 1..=4092
    pub rows: i32,
    /// 1..=3000000
    pub span: i32,
    /// read: f32 [rows][4][5120], at a multiple of 4
    pub wide: Spot,
    /// read: u8 [span], at a multiple of 16. f32 fn[24,20480], scale[3], base[24], B norm[5120]
    pub matrix: Spot,
    /// read and written: f32 [rows][4], at a multiple of 4
    pub pre: Spot,
    /// written: half [rows][5120], at a multiple of 16
    pub hidden: Spot,
    /// written: f32 [rows][20], at a multiple of 4
    pub mix: Spot,
}

#[repr(C)]
pub(crate) struct RawSinkhorn {
    rows: i32,
    span: i32,
    wide: u64,
    matrix: u64,
    pre: u64,
    hidden: u64,
    mix: u64,
}
const _: () = assert!(size_of::<RawSinkhorn>() == 48 && std::mem::offset_of!(RawSinkhorn, mix) == 40);

impl Sinkhorn {
    pub const NAME: &'static str = "state_sinkhorn";

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(5120)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes(span: i32) -> Option<u64> {
        bytes(8, &[whole(span)])
    }

    /// So many bytes `pre` has; none if the numbers make no size.
    pub fn pre_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `mix` has; none if the numbers make no size.
    pub fn mix_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(20)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4092)?;
        range("span", &[self.span], 1..=3000000)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 4)?;
        self.matrix.takes("matrix", Self::matrix_bytes(self.span), 16)?;
        self.pre.takes("pre", Self::pre_bytes(self.rows), 4)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.mix.takes("mix", Self::mix_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "wide", self.wide.first(Self::wide_bytes(self.rows))),
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes(self.span))),
            (Use::InOut, "pre", self.pre.first(Self::pre_bytes(self.rows))),
            (Use::Out, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
            (Use::Out, "mix", self.mix.first(Self::mix_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSinkhorn> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSinkhorn {
            rows: self.rows,
            span: self.span,
            wide: ground.address(self.wide)?,
            matrix: ground.address(self.matrix)?,
            pre: ground.address(self.pre)?,
            hidden: ground.address(self.hidden)?,
            mix: ground.address(self.mix)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.sinkhorn)(&raw, queue) }, of.why)
    }
}

/// wide[j] becomes gain[j] times result plus sum_i C[i,j] wide[i]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transport {
    /// 1..=4092
    pub rows: i32,
    /// read: f32 [rows][20], at a multiple of 4
    pub mix: Spot,
    /// 1..=4. one reduced vector or four local stripes
    pub shares: i32,
    /// read: half [shares][rows][5120], at a multiple of 16
    pub result: Spot,
    /// read and written: f32 [rows][4][5120], at a multiple of 4
    pub wide: Spot,
}

#[repr(C)]
pub(crate) struct RawTransport {
    rows: i32,
    mix: u64,
    shares: i32,
    result: u64,
    wide: u64,
}
const _: () = assert!(size_of::<RawTransport>() == 40 && std::mem::offset_of!(RawTransport, wide) == 32);

impl Transport {
    pub const NAME: &'static str = "state_transport";

    /// So many bytes `mix` has; none if the numbers make no size.
    pub fn mix_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(20)])
    }

    /// So many bytes `result` has; none if the numbers make no size.
    pub fn result_bytes(shares: i32, rows: i32) -> Option<u64> {
        bytes(16, &[whole(shares), whole(rows), whole(5120)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(5120)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4092)?;
        self.mix.takes("mix", Self::mix_bytes(self.rows), 4)?;
        range("shares", &[self.shares], 1..=4)?;
        self.result.takes("result", Self::result_bytes(self.shares, self.rows), 16)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "mix", self.mix.first(Self::mix_bytes(self.rows))),
            (Use::In, "result", self.result.first(Self::result_bytes(self.shares, self.rows))),
            (Use::InOut, "wide", self.wide.first(Self::wide_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawTransport> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawTransport {
            rows: self.rows,
            mix: ground.address(self.mix)?,
            shares: self.shares,
            result: ground.address(self.result)?,
            wide: ground.address(self.wide)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.transport)(&raw, queue) }, of.why)
    }
}

/// Elementwise mean of the four input streams before one of 37,38,39, times 2^-6 as in flash_read_tap
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tap {
    /// 1..=4092
    pub rows: i32,
    /// read: f32 [rows][4][5120], at a multiple of 4
    pub wide: Spot,
    /// written: half [rows][5120], at a multiple of 16
    pub mean: Spot,
}

#[repr(C)]
pub(crate) struct RawTap {
    rows: i32,
    wide: u64,
    mean: u64,
}
const _: () = assert!(size_of::<RawTap>() == 24 && std::mem::offset_of!(RawTap, mean) == 16);

impl Tap {
    pub const NAME: &'static str = "state_tap";

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(5120)])
    }

    /// So many bytes `mean` has; none if the numbers make no size.
    pub fn mean_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4092)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 4)?;
        self.mean.takes("mean", Self::mean_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "wide", self.wide.first(Self::wide_bytes(self.rows))),
            (Use::Out, "mean", self.mean.first(Self::mean_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawTap> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawTap {
            rows: self.rows,
            wide: ground.address(self.wide)?,
            mean: ground.address(self.mean)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.tap)(&raw, queue) }, of.why)
    }
}

/// Select the local Q, K, V, z, b and a rows from an intact projection
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeltaProject {
    /// 0..=3
    pub rank: i32,
    /// 2..=4
    pub cards: i32,
    /// 1..=4096
    pub rows: i32,
    /// read: half [rows][2048], at a multiple of 16
    pub hidden: Spot,
    /// read: half [12352][2048], at a multiple of 16
    pub matrix: Spot,
    /// written: half [rows][12352 / cards], at a multiple of 16
    pub projected: Spot,
}

#[repr(C)]
pub(crate) struct RawDeltaProject {
    rank: i32,
    cards: i32,
    rows: i32,
    hidden: u64,
    matrix: u64,
    projected: u64,
}
const _: () = assert!(size_of::<RawDeltaProject>() == 40 && std::mem::offset_of!(RawDeltaProject, projected) == 32);

impl DeltaProject {
    pub const NAME: &'static str = "state_delta_project";

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(16, &[whole(12352), whole(2048)])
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
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawDeltaProject> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawDeltaProject {
            rank: self.rank,
            cards: self.cards,
            rows: self.rows,
            hidden: ground.address(self.hidden)?,
            matrix: ground.address(self.matrix)?,
            projected: ground.address(self.projected)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.delta_project)(&raw, queue) }, of.why)
    }
}

/// One Q and K per pair of local value heads
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeltaPart {
    /// 0..=3
    pub rank: i32,
    /// 2..=4
    pub cards: i32,
    /// 1..=4096
    pub rows: i32,
    /// 1..=8
    pub keep: i32,
    /// read: half [rows][12352 / cards], at a multiple of 16
    pub projected: Spot,
    /// read: half [8192][4], at a multiple of 16
    pub conv: Spot,
    /// read: half [32 / cards], at a multiple of 16
    pub decay: Spot,
    /// read: half [32 / cards], at a multiple of 16
    pub bias: Spot,
    /// read: half [128], at a multiple of 16
    pub norm: Spot,
    /// read: half [3][8192 / cards], at a multiple of 16
    pub past: Spot,
    /// read: f32 [32 / cards][128][128], at a multiple of 4
    pub before: Spot,
    /// written: half [keep][3][8192 / cards], at a multiple of 16
    pub history: Spot,
    /// written: f32 [keep][32 / cards][128][128], at a multiple of 4
    pub matrices: Spot,
    /// written: half [rows][4096 / cards], at a multiple of 16
    pub output: Spot,
    /// work space: f32 [rows][8192 / cards], at a multiple of 4
    pub scratch: Spot,
}

#[repr(C)]
pub(crate) struct RawDeltaPart {
    rank: i32,
    cards: i32,
    rows: i32,
    keep: i32,
    projected: u64,
    conv: u64,
    decay: u64,
    bias: u64,
    norm: u64,
    past: u64,
    before: u64,
    history: u64,
    matrices: u64,
    output: u64,
    scratch: u64,
}
const _: () = assert!(size_of::<RawDeltaPart>() == 104 && std::mem::offset_of!(RawDeltaPart, scratch) == 96);

impl DeltaPart {
    pub const NAME: &'static str = "state_delta_part";

    /// So many bytes `projected` has; none if the numbers make no size.
    pub fn projected_bytes(rows: i32, cards: i32) -> Option<u64> {
        bytes(16, &[whole(rows), over(whole(12352), whole(cards))])
    }

    /// So many bytes `conv` has; none if the numbers make no size.
    pub fn conv_bytes() -> Option<u64> {
        bytes(16, &[whole(8192), whole(4)])
    }

    /// So many bytes `decay` has; none if the numbers make no size.
    pub fn decay_bytes(cards: i32) -> Option<u64> {
        bytes(16, &[over(whole(32), whole(cards))])
    }

    /// So many bytes `bias` has; none if the numbers make no size.
    pub fn bias_bytes(cards: i32) -> Option<u64> {
        bytes(16, &[over(whole(32), whole(cards))])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(16, &[whole(128)])
    }

    /// So many bytes `past` has; none if the numbers make no size.
    pub fn past_bytes(cards: i32) -> Option<u64> {
        bytes(16, &[whole(3), over(whole(8192), whole(cards))])
    }

    /// So many bytes `before` has; none if the numbers make no size.
    pub fn before_bytes(cards: i32) -> Option<u64> {
        bytes(32, &[over(whole(32), whole(cards)), whole(128), whole(128)])
    }

    /// So many bytes `history` has; none if the numbers make no size.
    pub fn history_bytes(keep: i32, cards: i32) -> Option<u64> {
        bytes(16, &[whole(keep), whole(3), over(whole(8192), whole(cards))])
    }

    /// So many bytes `matrices` has; none if the numbers make no size.
    pub fn matrices_bytes(keep: i32, cards: i32) -> Option<u64> {
        bytes(32, &[whole(keep), over(whole(32), whole(cards)), whole(128), whole(128)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32, cards: i32) -> Option<u64> {
        bytes(16, &[whole(rows), over(whole(4096), whole(cards))])
    }

    /// So many bytes `scratch` has; none if the numbers make no size.
    pub fn scratch_bytes(rows: i32, cards: i32) -> Option<u64> {
        bytes(32, &[whole(rows), over(whole(8192), whole(cards))])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 2..=4)?;
        range("rows", &[self.rows], 1..=4096)?;
        range("keep", &[self.keep], 1..=8)?;
        self.projected.takes("projected", Self::projected_bytes(self.rows, self.cards), 16)?;
        self.conv.takes("conv", Self::conv_bytes(), 16)?;
        self.decay.takes("decay", Self::decay_bytes(self.cards), 16)?;
        self.bias.takes("bias", Self::bias_bytes(self.cards), 16)?;
        self.norm.takes("norm", Self::norm_bytes(), 16)?;
        self.past.takes("past", Self::past_bytes(self.cards), 16)?;
        self.before.takes("before", Self::before_bytes(self.cards), 4)?;
        self.history.takes("history", Self::history_bytes(self.keep, self.cards), 16)?;
        self.matrices.takes("matrices", Self::matrices_bytes(self.keep, self.cards), 4)?;
        self.output.takes("output", Self::output_bytes(self.rows, self.cards), 16)?;
        self.scratch.takes("scratch", Self::scratch_bytes(self.rows, self.cards), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "projected", self.projected.first(Self::projected_bytes(self.rows, self.cards))),
            (Use::In, "conv", self.conv.first(Self::conv_bytes())),
            (Use::In, "decay", self.decay.first(Self::decay_bytes(self.cards))),
            (Use::In, "bias", self.bias.first(Self::bias_bytes(self.cards))),
            (Use::In, "norm", self.norm.first(Self::norm_bytes())),
            (Use::In, "past", self.past.first(Self::past_bytes(self.cards))),
            (Use::In, "before", self.before.first(Self::before_bytes(self.cards))),
            (Use::Out, "history", self.history.first(Self::history_bytes(self.keep, self.cards))),
            (Use::Out, "matrices", self.matrices.first(Self::matrices_bytes(self.keep, self.cards))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows, self.cards))),
            (Use::Work, "scratch", self.scratch.first(Self::scratch_bytes(self.rows, self.cards))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawDeltaPart> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawDeltaPart {
            rank: self.rank,
            cards: self.cards,
            rows: self.rows,
            keep: self.keep,
            projected: ground.address(self.projected)?,
            conv: ground.address(self.conv)?,
            decay: ground.address(self.decay)?,
            bias: ground.address(self.bias)?,
            norm: ground.address(self.norm)?,
            past: ground.address(self.past)?,
            before: ground.address(self.before)?,
            history: ground.address(self.history)?,
            matrices: ground.address(self.matrices)?,
            output: ground.address(self.output)?,
            scratch: ground.address(self.scratch)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.delta_part)(&raw, queue) }, of.why)
    }
}

/// Take rank-ordered FP32 sums while loading the four-stream mixer
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenMix {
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
    /// read and written: f32 [rows][4][2048], at a multiple of 4
    pub wide: Spot,
    /// read: half [4][2048], at a multiple of 16
    pub norm: Spot,
    /// read: half [256][8192], at a multiple of 16
    pub down: Spot,
    /// read: half [8192][256], at a multiple of 16
    pub up: Spot,
    /// read: half [4][8192], at a multiple of 16; may be missing
    pub block: Option<Spot>,
    /// written: half [rows][2048], at a multiple of 16
    pub hidden: Spot,
    /// read and written: f32 [rows][4], at a multiple of 4
    pub gains: Spot,
    /// work space: f32 [rows][8192 + 256], at a multiple of 4
    pub scratch: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenMix {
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
    wide: u64,
    norm: u64,
    down: u64,
    up: u64,
    block: u64,
    hidden: u64,
    gains: u64,
    scratch: u64,
}
const _: () = assert!(size_of::<RawQwenMix>() == 128 && std::mem::offset_of!(RawQwenMix, scratch) == 120);

impl QwenMix {
    pub const NAME: &'static str = "state_qwen_mix";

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

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(2048)])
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

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `gains` has; none if the numbers make no size.
    pub fn gains_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4)])
    }

    /// So many bytes `scratch` has; none if the numbers make no size.
    pub fn scratch_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), plus(whole(8192), whole(256))])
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
        self.wide.takes("wide", Self::wide_bytes(self.rows), 4)?;
        self.norm.takes("norm", Self::norm_bytes(), 16)?;
        self.down.takes("down", Self::down_bytes(), 16)?;
        self.up.takes("up", Self::up_bytes(), 16)?;
        self.block.map_or(Ok(()), |spot| spot.takes("block", Self::block_bytes(), 16))?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.gains.takes("gains", Self::gains_bytes(self.rows), 4)?;
        self.scratch.takes("scratch", Self::scratch_bytes(self.rows), 4)?;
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
            Some((Use::InOut, "wide", self.wide.first(Self::wide_bytes(self.rows)))),
            Some((Use::In, "norm", self.norm.first(Self::norm_bytes()))),
            Some((Use::In, "down", self.down.first(Self::down_bytes()))),
            Some((Use::In, "up", self.up.first(Self::up_bytes()))),
            self.block.map(|spot| (Use::In, "block", spot.first(Self::block_bytes()))),
            Some((Use::Out, "hidden", self.hidden.first(Self::hidden_bytes(self.rows)))),
            Some((Use::InOut, "gains", self.gains.first(Self::gains_bytes(self.rows)))),
            Some((Use::Work, "scratch", self.scratch.first(Self::scratch_bytes(self.rows)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenMix> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenMix {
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
            wide: ground.address(self.wide)?,
            norm: ground.address(self.norm)?,
            down: ground.address(self.down)?,
            up: ground.address(self.up)?,
            block: self.block.map_or(Ok(0), |spot| ground.address(spot))?,
            hidden: ground.address(self.hidden)?,
            gains: ground.address(self.gains)?,
            scratch: ground.address(self.scratch)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_mix)(&raw, queue) }, of.why)
    }
}

/// The four streams of up to sixteen rows, each of four cards a quarter of both matrices; before it, if named, a half layer's last matrix
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenMixer {
    /// 0..=3
    pub rank: i32,
    /// 1..=16
    pub rows: i32,
    /// 0..=1
    pub incoming: i32,
    /// read: half [rows][1024], at a multiple of 16; may be missing
    pub seen: Option<Spot>,
    /// read: half [2048][4096], at a multiple of 16; may be missing
    pub matrix: Option<Spot>,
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
    /// read and written: f32 [rows][4][2048], at a multiple of 16
    pub wide: Spot,
    /// read: half [4][2048], at a multiple of 16
    pub norm: Spot,
    /// read: half [256][8192], at a multiple of 16
    pub down: Spot,
    /// read: half [8192][256], at a multiple of 16
    pub up: Spot,
    /// read: half [4][8192], at a multiple of 16; may be missing
    pub block: Option<Spot>,
    /// written: half [rows][2048], at a multiple of 16
    pub hidden: Spot,
    /// read and written: f32 [rows][4], at a multiple of 4
    pub gains: Spot,
    /// read and written: f32 [147664], at a multiple of 16
    pub work: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenMixer {
    rank: i32,
    rows: i32,
    incoming: i32,
    seen: u64,
    matrix: u64,
    state: u64,
    post0: u64,
    post1: u64,
    post2: u64,
    post3: u64,
    wide: u64,
    norm: u64,
    down: u64,
    up: u64,
    block: u64,
    hidden: u64,
    gains: u64,
    work: u64,
}
const _: () = assert!(size_of::<RawQwenMixer>() == 136 && std::mem::offset_of!(RawQwenMixer, work) == 128);

impl QwenMixer {
    pub const NAME: &'static str = "state_qwen_mixer";

    /// So many bytes `seen` has; none if the numbers make no size.
    pub fn seen_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(1024)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(16, &[whole(2048), whole(4096)])
    }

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

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(2048)])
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

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `gains` has; none if the numbers make no size.
    pub fn gains_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4)])
    }

    /// So many bytes `work` has; none if the numbers make no size.
    pub fn work_bytes() -> Option<u64> {
        bytes(32, &[whole(147664)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("rows", &[self.rows], 1..=16)?;
        range("incoming", &[self.incoming], 0..=1)?;
        self.seen.map_or(Ok(()), |spot| spot.takes("seen", Self::seen_bytes(self.rows), 16))?;
        self.matrix.map_or(Ok(()), |spot| spot.takes("matrix", Self::matrix_bytes(), 16))?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.post0.takes("post0", Self::post0_bytes(), 16)?;
        self.post1.takes("post1", Self::post1_bytes(), 16)?;
        self.post2.takes("post2", Self::post2_bytes(), 16)?;
        self.post3.takes("post3", Self::post3_bytes(), 16)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 16)?;
        self.norm.takes("norm", Self::norm_bytes(), 16)?;
        self.down.takes("down", Self::down_bytes(), 16)?;
        self.up.takes("up", Self::up_bytes(), 16)?;
        self.block.map_or(Ok(()), |spot| spot.takes("block", Self::block_bytes(), 16))?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.gains.takes("gains", Self::gains_bytes(self.rows), 4)?;
        self.work.takes("work", Self::work_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            self.seen.map(|spot| (Use::In, "seen", spot.first(Self::seen_bytes(self.rows)))),
            self.matrix.map(|spot| (Use::In, "matrix", spot.first(Self::matrix_bytes()))),
            Some((Use::InOut, "state", self.state.first(Self::state_bytes()))),
            Some((Use::InOut, "post0", self.post0.first(Self::post0_bytes()))),
            Some((Use::InOut, "post1", self.post1.first(Self::post1_bytes()))),
            Some((Use::InOut, "post2", self.post2.first(Self::post2_bytes()))),
            Some((Use::InOut, "post3", self.post3.first(Self::post3_bytes()))),
            Some((Use::InOut, "wide", self.wide.first(Self::wide_bytes(self.rows)))),
            Some((Use::In, "norm", self.norm.first(Self::norm_bytes()))),
            Some((Use::In, "down", self.down.first(Self::down_bytes()))),
            Some((Use::In, "up", self.up.first(Self::up_bytes()))),
            self.block.map(|spot| (Use::In, "block", spot.first(Self::block_bytes()))),
            Some((Use::Out, "hidden", self.hidden.first(Self::hidden_bytes(self.rows)))),
            Some((Use::InOut, "gains", self.gains.first(Self::gains_bytes(self.rows)))),
            Some((Use::InOut, "work", self.work.first(Self::work_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenMixer> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenMixer {
            rank: self.rank,
            rows: self.rows,
            incoming: self.incoming,
            seen: self.seen.map_or(Ok(0), |spot| ground.address(spot))?,
            matrix: self.matrix.map_or(Ok(0), |spot| ground.address(spot))?,
            state: ground.address(self.state)?,
            post0: ground.address(self.post0)?,
            post1: ground.address(self.post1)?,
            post2: ground.address(self.post2)?,
            post3: ground.address(self.post3)?,
            wide: ground.address(self.wide)?,
            norm: ground.address(self.norm)?,
            down: ground.address(self.down)?,
            up: ground.address(self.up)?,
            block: self.block.map_or(Ok(0), |spot| ground.address(spot))?,
            hidden: ground.address(self.hidden)?,
            gains: ground.address(self.gains)?,
            work: ground.address(self.work)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_mixer)(&raw, queue) }, of.why)
    }
}

/// All of a state layer that comes before its experts, for up to sixteen rows of up to eight chats on one of four cards, with the mixer behind it
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenDelta {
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
    /// 188928..=67108864. bytes from a chat's tapes to those of the next slot, a multiple of 16
    pub stride: i32,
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
    /// read and written: half [rows][2048], at a multiple of 16. taken by the projection, then given by the mixer
    pub hidden: Spot,
    /// read: half [12352][2048], at a multiple of 16
    pub matrix: Spot,
    /// read: half [8192][4], at a multiple of 16
    pub conv: Spot,
    /// read: half [8], at a multiple of 16
    pub decay: Spot,
    /// read: half [8], at a multiple of 16
    pub bias: Spot,
    /// read: half [128], at a multiple of 16
    pub norm: Spot,
    /// read: i32 [slots][4], at a multiple of 4. one word: rows of the chat's last round that stayed + 16 * the tape they are in + 32 if the past is in tail
    pub pending: Spot,
    /// read and written: f32 [slots][8][128][128], at a multiple of 16. the state before the rows of the last round, then before these
    pub before: Spot,
    /// read: half [slots][3][2048], at a multiple of 16
    pub tail: Spot,
    /// read and written: u8 [slots][stride], at a multiple of 16. what the rows of two rounds do to the state: the first 188,928 bytes of a slot's part
    pub tapes: Spot,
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
    /// read and written: u32 [123456], at a multiple of 16
    pub work: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenDelta {
    rank: i32,
    rows: i32,
    slots: i32,
    which: [i32; 8],
    counts: [i32; 8],
    stride: i32,
    state: u64,
    post0: u64,
    post1: u64,
    post2: u64,
    post3: u64,
    hidden: u64,
    matrix: u64,
    conv: u64,
    decay: u64,
    bias: u64,
    norm: u64,
    pending: u64,
    before: u64,
    tail: u64,
    tapes: u64,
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
const _: () = assert!(size_of::<RawQwenDelta>() == 280 && std::mem::offset_of!(RawQwenDelta, work) == 272);

impl QwenDelta {
    pub const NAME: &'static str = "state_qwen_delta";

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

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(16, &[whole(12352), whole(2048)])
    }

    /// So many bytes `conv` has; none if the numbers make no size.
    pub fn conv_bytes() -> Option<u64> {
        bytes(16, &[whole(8192), whole(4)])
    }

    /// So many bytes `decay` has; none if the numbers make no size.
    pub fn decay_bytes() -> Option<u64> {
        bytes(16, &[whole(8)])
    }

    /// So many bytes `bias` has; none if the numbers make no size.
    pub fn bias_bytes() -> Option<u64> {
        bytes(16, &[whole(8)])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(16, &[whole(128)])
    }

    /// So many bytes `pending` has; none if the numbers make no size.
    pub fn pending_bytes(slots: i32) -> Option<u64> {
        bytes(32, &[whole(slots), whole(4)])
    }

    /// So many bytes `before` has; none if the numbers make no size.
    pub fn before_bytes(slots: i32) -> Option<u64> {
        bytes(32, &[whole(slots), whole(8), whole(128), whole(128)])
    }

    /// So many bytes `tail` has; none if the numbers make no size.
    pub fn tail_bytes(slots: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(3), whole(2048)])
    }

    /// So many bytes `tapes` has; none if the numbers make no size.
    pub fn tapes_bytes(slots: i32, stride: i32) -> Option<u64> {
        bytes(8, &[whole(slots), whole(stride)])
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
        bytes(32, &[whole(123456)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("rows", &[self.rows], 1..=16)?;
        range("slots", &[self.slots], 1..=64)?;
        range("which", &self.which, 0..=63)?;
        range("counts", &self.counts, 0..=8)?;
        range("stride", &[self.stride], 188928..=67108864)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.post0.takes("post0", Self::post0_bytes(), 16)?;
        self.post1.takes("post1", Self::post1_bytes(), 16)?;
        self.post2.takes("post2", Self::post2_bytes(), 16)?;
        self.post3.takes("post3", Self::post3_bytes(), 16)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        self.conv.takes("conv", Self::conv_bytes(), 16)?;
        self.decay.takes("decay", Self::decay_bytes(), 16)?;
        self.bias.takes("bias", Self::bias_bytes(), 16)?;
        self.norm.takes("norm", Self::norm_bytes(), 16)?;
        self.pending.takes("pending", Self::pending_bytes(self.slots), 4)?;
        self.before.takes("before", Self::before_bytes(self.slots), 16)?;
        self.tail.takes("tail", Self::tail_bytes(self.slots), 16)?;
        self.tapes.takes("tapes", Self::tapes_bytes(self.slots, self.stride), 16)?;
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
            Some((Use::InOut, "hidden", self.hidden.first(Self::hidden_bytes(self.rows)))),
            Some((Use::In, "matrix", self.matrix.first(Self::matrix_bytes()))),
            Some((Use::In, "conv", self.conv.first(Self::conv_bytes()))),
            Some((Use::In, "decay", self.decay.first(Self::decay_bytes()))),
            Some((Use::In, "bias", self.bias.first(Self::bias_bytes()))),
            Some((Use::In, "norm", self.norm.first(Self::norm_bytes()))),
            Some((Use::In, "pending", self.pending.first(Self::pending_bytes(self.slots)))),
            Some((Use::InOut, "before", self.before.first(Self::before_bytes(self.slots)))),
            Some((Use::In, "tail", self.tail.first(Self::tail_bytes(self.slots)))),
            Some((Use::InOut, "tapes", self.tapes.first(Self::tapes_bytes(self.slots, self.stride)))),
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
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenDelta> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenDelta {
            rank: self.rank,
            rows: self.rows,
            slots: self.slots,
            which: self.which,
            counts: self.counts,
            stride: self.stride,
            state: ground.address(self.state)?,
            post0: ground.address(self.post0)?,
            post1: ground.address(self.post1)?,
            post2: ground.address(self.post2)?,
            post3: ground.address(self.post3)?,
            hidden: ground.address(self.hidden)?,
            matrix: ground.address(self.matrix)?,
            conv: ground.address(self.conv)?,
            decay: ground.address(self.decay)?,
            bias: ground.address(self.bias)?,
            norm: ground.address(self.norm)?,
            pending: ground.address(self.pending)?,
            before: ground.address(self.before)?,
            tail: ground.address(self.tail)?,
            tapes: ground.address(self.tapes)?,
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

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_delta)(&raw, queue) }, of.why)
    }
}

/// What the n-grams of up to sixteen rows stand for, one of four cards' part: its stream's keys, and a quarter of the values, which all are told
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenFeatures {
    /// 0..=3
    pub rank: i32,
    /// 1..=16. one chat's stand together
    pub rows: i32,
    /// 1..=64
    pub slots: i32,
    /// 0..=63. each chat's slot
    pub which: [i32; 8],
    /// 0..=8. each chat's rows; 0 behind the last one
    pub counts: [i32; 8],
    /// 16..=67108864. bytes from a slot's letters to those of the next one; this and the next one are multiples of 16
    pub stride: i32,
    /// 0..=67108848. where in a slot's letters its rows' features stand, as qwen_lexical has them: 2,048 bytes a row
    pub first: i32,
    /// 0.005126953125
    pub scale: f32,
    /// read: u8 [slots][stride], at a multiple of 16
    pub letters: Spot,
    /// read: half [8192][2048], at a multiple of 16. read is this card's quarter of both
    pub key: Spot,
    /// read: half [2048][2048], at a multiple of 16
    pub value: Spot,
    /// written: f32 [rows][2048], at a multiple of 16
    pub keys: Spot,
    /// read and written: u8 [131328], at a multiple of 16. links/qwen_lexed.cuh
    pub mail0: Spot,
    /// read and written: u8 [131328], at a multiple of 16
    pub mail1: Spot,
    /// read and written: u8 [131328], at a multiple of 16
    pub mail2: Spot,
    /// read and written: u8 [131328], at a multiple of 16
    pub mail3: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenFeatures {
    rank: i32,
    rows: i32,
    slots: i32,
    which: [i32; 8],
    counts: [i32; 8],
    stride: i32,
    first: i32,
    scale: f32,
    letters: u64,
    key: u64,
    value: u64,
    keys: u64,
    mail0: u64,
    mail1: u64,
    mail2: u64,
    mail3: u64,
}
const _: () = assert!(size_of::<RawQwenFeatures>() == 152 && std::mem::offset_of!(RawQwenFeatures, mail3) == 144);

impl QwenFeatures {
    pub const NAME: &'static str = "state_qwen_features";

    /// So many bytes `letters` has; none if the numbers make no size.
    pub fn letters_bytes(slots: i32, stride: i32) -> Option<u64> {
        bytes(8, &[whole(slots), whole(stride)])
    }

    /// So many bytes `key` has; none if the numbers make no size.
    pub fn key_bytes() -> Option<u64> {
        bytes(16, &[whole(8192), whole(2048)])
    }

    /// So many bytes `value` has; none if the numbers make no size.
    pub fn value_bytes() -> Option<u64> {
        bytes(16, &[whole(2048), whole(2048)])
    }

    /// So many bytes `keys` has; none if the numbers make no size.
    pub fn keys_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(2048)])
    }

    /// So many bytes `mail0` has; none if the numbers make no size.
    pub fn mail0_bytes() -> Option<u64> {
        bytes(8, &[whole(131328)])
    }

    /// So many bytes `mail1` has; none if the numbers make no size.
    pub fn mail1_bytes() -> Option<u64> {
        bytes(8, &[whole(131328)])
    }

    /// So many bytes `mail2` has; none if the numbers make no size.
    pub fn mail2_bytes() -> Option<u64> {
        bytes(8, &[whole(131328)])
    }

    /// So many bytes `mail3` has; none if the numbers make no size.
    pub fn mail3_bytes() -> Option<u64> {
        bytes(8, &[whole(131328)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("rows", &[self.rows], 1..=16)?;
        range("slots", &[self.slots], 1..=64)?;
        range("which", &self.which, 0..=63)?;
        range("counts", &self.counts, 0..=8)?;
        range("stride", &[self.stride], 16..=67108864)?;
        range("first", &[self.first], 0..=67108848)?;
        self.letters.takes("letters", Self::letters_bytes(self.slots, self.stride), 16)?;
        self.key.takes("key", Self::key_bytes(), 16)?;
        self.value.takes("value", Self::value_bytes(), 16)?;
        self.keys.takes("keys", Self::keys_bytes(self.rows), 16)?;
        self.mail0.takes("mail0", Self::mail0_bytes(), 16)?;
        self.mail1.takes("mail1", Self::mail1_bytes(), 16)?;
        self.mail2.takes("mail2", Self::mail2_bytes(), 16)?;
        self.mail3.takes("mail3", Self::mail3_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "letters", self.letters.first(Self::letters_bytes(self.slots, self.stride))),
            (Use::In, "key", self.key.first(Self::key_bytes())),
            (Use::In, "value", self.value.first(Self::value_bytes())),
            (Use::Out, "keys", self.keys.first(Self::keys_bytes(self.rows))),
            (Use::InOut, "mail0", self.mail0.first(Self::mail0_bytes())),
            (Use::InOut, "mail1", self.mail1.first(Self::mail1_bytes())),
            (Use::InOut, "mail2", self.mail2.first(Self::mail2_bytes())),
            (Use::InOut, "mail3", self.mail3.first(Self::mail3_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenFeatures> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenFeatures {
            rank: self.rank,
            rows: self.rows,
            slots: self.slots,
            which: self.which,
            counts: self.counts,
            stride: self.stride,
            first: self.first,
            scale: self.scale,
            letters: ground.address(self.letters)?,
            key: ground.address(self.key)?,
            value: ground.address(self.value)?,
            keys: ground.address(self.keys)?,
            mail0: ground.address(self.mail0)?,
            mail1: ground.address(self.mail1)?,
            mail2: ground.address(self.mail2)?,
            mail3: ground.address(self.mail3)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_features)(&raw, queue) }, of.why)
    }
}

/// The n-gram update of up to sixteen rows on one of four cards, behind the first layer's experts, and the mixer behind it
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenLexed {
    /// 0..=3
    pub rank: i32,
    /// 1..=16
    pub rows: i32,
    /// 1..=64
    pub slots: i32,
    /// 0..=63
    pub which: [i32; 8],
    /// 0..=8
    pub counts: [i32; 8],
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
    /// read and written: u8 [131328], at a multiple of 16. as qwen_features has filled them; zero behind this
    pub mail0: Spot,
    /// read and written: u8 [131328], at a multiple of 16
    pub mail1: Spot,
    /// read and written: u8 [131328], at a multiple of 16
    pub mail2: Spot,
    /// read and written: u8 [131328], at a multiple of 16
    pub mail3: Spot,
    /// written: half [rows][2048], at a multiple of 16
    pub hidden: Spot,
    /// read: f32 [rows][2048], at a multiple of 16
    pub keys: Spot,
    /// read: half [4][2048], at a multiple of 16. these five as qwen_lexical has them
    pub nk: Spot,
    /// read: half [4][2048], at a multiple of 16
    pub nq: Spot,
    /// read: half [4][2048], at a multiple of 16
    pub nc: Spot,
    /// read: half [8192][4], at a multiple of 16
    pub conv: Spot,
    /// read: half [slots][9][8192], at a multiple of 16
    pub past: Spot,
    /// read and written: half [slots][8][9][8192], at a multiple of 16. behind each of a chat's rows
    pub history: Spot,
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
    /// read and written: f32 [rows][4], at a multiple of 4
    pub gains: Spot,
    /// read and written: f32 [147664], at a multiple of 16
    pub mix_work: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenLexed {
    rank: i32,
    rows: i32,
    slots: i32,
    which: [i32; 8],
    counts: [i32; 8],
    state: u64,
    post0: u64,
    post1: u64,
    post2: u64,
    post3: u64,
    mail0: u64,
    mail1: u64,
    mail2: u64,
    mail3: u64,
    hidden: u64,
    keys: u64,
    nk: u64,
    nq: u64,
    nc: u64,
    conv: u64,
    past: u64,
    history: u64,
    wide: u64,
    mix_norm: u64,
    mix_down: u64,
    mix_up: u64,
    mix_block: u64,
    gains: u64,
    mix_work: u64,
}
const _: () = assert!(size_of::<RawQwenLexed>() == 272 && std::mem::offset_of!(RawQwenLexed, mix_work) == 264);

impl QwenLexed {
    pub const NAME: &'static str = "state_qwen_lexed";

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

    /// So many bytes `mail0` has; none if the numbers make no size.
    pub fn mail0_bytes() -> Option<u64> {
        bytes(8, &[whole(131328)])
    }

    /// So many bytes `mail1` has; none if the numbers make no size.
    pub fn mail1_bytes() -> Option<u64> {
        bytes(8, &[whole(131328)])
    }

    /// So many bytes `mail2` has; none if the numbers make no size.
    pub fn mail2_bytes() -> Option<u64> {
        bytes(8, &[whole(131328)])
    }

    /// So many bytes `mail3` has; none if the numbers make no size.
    pub fn mail3_bytes() -> Option<u64> {
        bytes(8, &[whole(131328)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `keys` has; none if the numbers make no size.
    pub fn keys_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(2048)])
    }

    /// So many bytes `nk` has; none if the numbers make no size.
    pub fn nk_bytes() -> Option<u64> {
        bytes(16, &[whole(4), whole(2048)])
    }

    /// So many bytes `nq` has; none if the numbers make no size.
    pub fn nq_bytes() -> Option<u64> {
        bytes(16, &[whole(4), whole(2048)])
    }

    /// So many bytes `nc` has; none if the numbers make no size.
    pub fn nc_bytes() -> Option<u64> {
        bytes(16, &[whole(4), whole(2048)])
    }

    /// So many bytes `conv` has; none if the numbers make no size.
    pub fn conv_bytes() -> Option<u64> {
        bytes(16, &[whole(8192), whole(4)])
    }

    /// So many bytes `past` has; none if the numbers make no size.
    pub fn past_bytes(slots: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(9), whole(8192)])
    }

    /// So many bytes `history` has; none if the numbers make no size.
    pub fn history_bytes(slots: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(8), whole(9), whole(8192)])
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

    /// So many bytes `gains` has; none if the numbers make no size.
    pub fn gains_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4)])
    }

    /// So many bytes `mix_work` has; none if the numbers make no size.
    pub fn mix_work_bytes() -> Option<u64> {
        bytes(32, &[whole(147664)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("rows", &[self.rows], 1..=16)?;
        range("slots", &[self.slots], 1..=64)?;
        range("which", &self.which, 0..=63)?;
        range("counts", &self.counts, 0..=8)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.post0.takes("post0", Self::post0_bytes(), 16)?;
        self.post1.takes("post1", Self::post1_bytes(), 16)?;
        self.post2.takes("post2", Self::post2_bytes(), 16)?;
        self.post3.takes("post3", Self::post3_bytes(), 16)?;
        self.mail0.takes("mail0", Self::mail0_bytes(), 16)?;
        self.mail1.takes("mail1", Self::mail1_bytes(), 16)?;
        self.mail2.takes("mail2", Self::mail2_bytes(), 16)?;
        self.mail3.takes("mail3", Self::mail3_bytes(), 16)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.keys.takes("keys", Self::keys_bytes(self.rows), 16)?;
        self.nk.takes("nk", Self::nk_bytes(), 16)?;
        self.nq.takes("nq", Self::nq_bytes(), 16)?;
        self.nc.takes("nc", Self::nc_bytes(), 16)?;
        self.conv.takes("conv", Self::conv_bytes(), 16)?;
        self.past.takes("past", Self::past_bytes(self.slots), 16)?;
        self.history.takes("history", Self::history_bytes(self.slots), 16)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 16)?;
        self.mix_norm.takes("mix_norm", Self::mix_norm_bytes(), 16)?;
        self.mix_down.takes("mix_down", Self::mix_down_bytes(), 16)?;
        self.mix_up.takes("mix_up", Self::mix_up_bytes(), 16)?;
        self.mix_block.map_or(Ok(()), |spot| spot.takes("mix_block", Self::mix_block_bytes(), 16))?;
        self.gains.takes("gains", Self::gains_bytes(self.rows), 4)?;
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
            Some((Use::InOut, "mail0", self.mail0.first(Self::mail0_bytes()))),
            Some((Use::InOut, "mail1", self.mail1.first(Self::mail1_bytes()))),
            Some((Use::InOut, "mail2", self.mail2.first(Self::mail2_bytes()))),
            Some((Use::InOut, "mail3", self.mail3.first(Self::mail3_bytes()))),
            Some((Use::Out, "hidden", self.hidden.first(Self::hidden_bytes(self.rows)))),
            Some((Use::In, "keys", self.keys.first(Self::keys_bytes(self.rows)))),
            Some((Use::In, "nk", self.nk.first(Self::nk_bytes()))),
            Some((Use::In, "nq", self.nq.first(Self::nq_bytes()))),
            Some((Use::In, "nc", self.nc.first(Self::nc_bytes()))),
            Some((Use::In, "conv", self.conv.first(Self::conv_bytes()))),
            Some((Use::In, "past", self.past.first(Self::past_bytes(self.slots)))),
            Some((Use::InOut, "history", self.history.first(Self::history_bytes(self.slots)))),
            Some((Use::InOut, "wide", self.wide.first(Self::wide_bytes(self.rows)))),
            Some((Use::In, "mix_norm", self.mix_norm.first(Self::mix_norm_bytes()))),
            Some((Use::In, "mix_down", self.mix_down.first(Self::mix_down_bytes()))),
            Some((Use::In, "mix_up", self.mix_up.first(Self::mix_up_bytes()))),
            self.mix_block.map(|spot| (Use::In, "mix_block", spot.first(Self::mix_block_bytes()))),
            Some((Use::InOut, "gains", self.gains.first(Self::gains_bytes(self.rows)))),
            Some((Use::InOut, "mix_work", self.mix_work.first(Self::mix_work_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenLexed> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenLexed {
            rank: self.rank,
            rows: self.rows,
            slots: self.slots,
            which: self.which,
            counts: self.counts,
            state: ground.address(self.state)?,
            post0: ground.address(self.post0)?,
            post1: ground.address(self.post1)?,
            post2: ground.address(self.post2)?,
            post3: ground.address(self.post3)?,
            mail0: ground.address(self.mail0)?,
            mail1: ground.address(self.mail1)?,
            mail2: ground.address(self.mail2)?,
            mail3: ground.address(self.mail3)?,
            hidden: ground.address(self.hidden)?,
            keys: ground.address(self.keys)?,
            nk: ground.address(self.nk)?,
            nq: ground.address(self.nq)?,
            nc: ground.address(self.nc)?,
            conv: ground.address(self.conv)?,
            past: ground.address(self.past)?,
            history: ground.address(self.history)?,
            wide: ground.address(self.wide)?,
            mix_norm: ground.address(self.mix_norm)?,
            mix_down: ground.address(self.mix_down)?,
            mix_up: ground.address(self.mix_up)?,
            mix_block: self.mix_block.map_or(Ok(0), |spot| ground.address(spot))?,
            gains: ground.address(self.gains)?,
            mix_work: ground.address(self.mix_work)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_lexed)(&raw, queue) }, of.why)
    }
}

/// Bring the rows of a chat's last written round that stayed into the states of all its state layers
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenSettle {
    /// 1..=48
    pub layers: i32,
    /// 1..=64
    pub slots: i32,
    /// 0..=63
    pub slot: i32,
    /// 188928..=67108864. as in qwen_delta, so the next two
    pub stride: i32,
    /// read: i32 [slots][4], at a multiple of 4
    pub pending: Spot,
    /// read: u8 [layers][slots][stride], at a multiple of 16
    pub tapes: Spot,
    /// read and written: f32 [layers][slots][8][128][128], at a multiple of 16
    pub before: Spot,
    /// read and written: half [layers][slots][3][2048], at a multiple of 16
    pub tail: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenSettle {
    layers: i32,
    slots: i32,
    slot: i32,
    stride: i32,
    pending: u64,
    tapes: u64,
    before: u64,
    tail: u64,
}
const _: () = assert!(size_of::<RawQwenSettle>() == 48 && std::mem::offset_of!(RawQwenSettle, tail) == 40);

impl QwenSettle {
    pub const NAME: &'static str = "state_qwen_settle";

    /// So many bytes `pending` has; none if the numbers make no size.
    pub fn pending_bytes(slots: i32) -> Option<u64> {
        bytes(32, &[whole(slots), whole(4)])
    }

    /// So many bytes `tapes` has; none if the numbers make no size.
    pub fn tapes_bytes(layers: i32, slots: i32, stride: i32) -> Option<u64> {
        bytes(8, &[whole(layers), whole(slots), whole(stride)])
    }

    /// So many bytes `before` has; none if the numbers make no size.
    pub fn before_bytes(layers: i32, slots: i32) -> Option<u64> {
        bytes(32, &[whole(layers), whole(slots), whole(8), whole(128), whole(128)])
    }

    /// So many bytes `tail` has; none if the numbers make no size.
    pub fn tail_bytes(layers: i32, slots: i32) -> Option<u64> {
        bytes(16, &[whole(layers), whole(slots), whole(3), whole(2048)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("layers", &[self.layers], 1..=48)?;
        range("slots", &[self.slots], 1..=64)?;
        range("slot", &[self.slot], 0..=63)?;
        range("stride", &[self.stride], 188928..=67108864)?;
        self.pending.takes("pending", Self::pending_bytes(self.slots), 4)?;
        self.tapes.takes("tapes", Self::tapes_bytes(self.layers, self.slots, self.stride), 16)?;
        self.before.takes("before", Self::before_bytes(self.layers, self.slots), 16)?;
        self.tail.takes("tail", Self::tail_bytes(self.layers, self.slots), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "pending", self.pending.first(Self::pending_bytes(self.slots))),
            (Use::In, "tapes", self.tapes.first(Self::tapes_bytes(self.layers, self.slots, self.stride))),
            (Use::InOut, "before", self.before.first(Self::before_bytes(self.layers, self.slots))),
            (Use::InOut, "tail", self.tail.first(Self::tail_bytes(self.layers, self.slots))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenSettle> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenSettle {
            layers: self.layers,
            slots: self.slots,
            slot: self.slot,
            stride: self.stride,
            pending: ground.address(self.pending)?,
            tapes: ground.address(self.tapes)?,
            before: ground.address(self.before)?,
            tail: ground.address(self.tail)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_settle)(&raw, queue) }, of.why)
    }
}

/// The four streams of up to sixteen rows on one card; before it, if named, a half layer's last matrix
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenMixerOne {
    /// 1..=16
    pub rows: i32,
    /// 0..=1
    pub incoming: i32,
    /// read: half [rows][4096], at a multiple of 16; may be missing
    pub seen: Option<Spot>,
    /// read: half [2048][4096], at a multiple of 16; may be missing
    pub matrix: Option<Spot>,
    /// read and written: u8 [256], at a multiple of 16
    pub state: Spot,
    /// read and written: u8 [419584], at a multiple of 16
    pub post: Spot,
    /// read and written: f32 [rows][4][2048], at a multiple of 16
    pub wide: Spot,
    /// read: half [4][2048], at a multiple of 16
    pub norm: Spot,
    /// read: half [256][8192], at a multiple of 16
    pub down: Spot,
    /// read: half [8192][256], at a multiple of 16
    pub up: Spot,
    /// read: half [4][8192], at a multiple of 16; may be missing
    pub block: Option<Spot>,
    /// written: half [rows][2048], at a multiple of 16
    pub hidden: Spot,
    /// read and written: f32 [rows][4], at a multiple of 4
    pub gains: Spot,
    /// read and written: f32 [590032], at a multiple of 16
    pub work: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenMixerOne {
    rows: i32,
    incoming: i32,
    seen: u64,
    matrix: u64,
    state: u64,
    post: u64,
    wide: u64,
    norm: u64,
    down: u64,
    up: u64,
    block: u64,
    hidden: u64,
    gains: u64,
    work: u64,
}
const _: () = assert!(size_of::<RawQwenMixerOne>() == 104 && std::mem::offset_of!(RawQwenMixerOne, work) == 96);

impl QwenMixerOne {
    pub const NAME: &'static str = "state_qwen_mixer_one";

    /// So many bytes `seen` has; none if the numbers make no size.
    pub fn seen_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(4096)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(16, &[whole(2048), whole(4096)])
    }

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `post` has; none if the numbers make no size.
    pub fn post_bytes() -> Option<u64> {
        bytes(8, &[whole(419584)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(2048)])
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

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `gains` has; none if the numbers make no size.
    pub fn gains_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4)])
    }

    /// So many bytes `work` has; none if the numbers make no size.
    pub fn work_bytes() -> Option<u64> {
        bytes(32, &[whole(590032)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=16)?;
        range("incoming", &[self.incoming], 0..=1)?;
        self.seen.map_or(Ok(()), |spot| spot.takes("seen", Self::seen_bytes(self.rows), 16))?;
        self.matrix.map_or(Ok(()), |spot| spot.takes("matrix", Self::matrix_bytes(), 16))?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.post.takes("post", Self::post_bytes(), 16)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 16)?;
        self.norm.takes("norm", Self::norm_bytes(), 16)?;
        self.down.takes("down", Self::down_bytes(), 16)?;
        self.up.takes("up", Self::up_bytes(), 16)?;
        self.block.map_or(Ok(()), |spot| spot.takes("block", Self::block_bytes(), 16))?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.gains.takes("gains", Self::gains_bytes(self.rows), 4)?;
        self.work.takes("work", Self::work_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            self.seen.map(|spot| (Use::In, "seen", spot.first(Self::seen_bytes(self.rows)))),
            self.matrix.map(|spot| (Use::In, "matrix", spot.first(Self::matrix_bytes()))),
            Some((Use::InOut, "state", self.state.first(Self::state_bytes()))),
            Some((Use::InOut, "post", self.post.first(Self::post_bytes()))),
            Some((Use::InOut, "wide", self.wide.first(Self::wide_bytes(self.rows)))),
            Some((Use::In, "norm", self.norm.first(Self::norm_bytes()))),
            Some((Use::In, "down", self.down.first(Self::down_bytes()))),
            Some((Use::In, "up", self.up.first(Self::up_bytes()))),
            self.block.map(|spot| (Use::In, "block", spot.first(Self::block_bytes()))),
            Some((Use::Out, "hidden", self.hidden.first(Self::hidden_bytes(self.rows)))),
            Some((Use::InOut, "gains", self.gains.first(Self::gains_bytes(self.rows)))),
            Some((Use::InOut, "work", self.work.first(Self::work_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenMixerOne> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenMixerOne {
            rows: self.rows,
            incoming: self.incoming,
            seen: self.seen.map_or(Ok(0), |spot| ground.address(spot))?,
            matrix: self.matrix.map_or(Ok(0), |spot| ground.address(spot))?,
            state: ground.address(self.state)?,
            post: ground.address(self.post)?,
            wide: ground.address(self.wide)?,
            norm: ground.address(self.norm)?,
            down: ground.address(self.down)?,
            up: ground.address(self.up)?,
            block: self.block.map_or(Ok(0), |spot| ground.address(spot))?,
            hidden: ground.address(self.hidden)?,
            gains: ground.address(self.gains)?,
            work: ground.address(self.work)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_mixer_one)(&raw, queue) }, of.why)
    }
}

/// The four streams of up to sixteen rows on one card with twelve-bit weights; before it, if named, a half layer's last matrix
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenMixerTwelveOne {
    /// 1..=16
    pub rows: i32,
    /// 0..=1
    pub incoming: i32,
    /// 2^(by - 3) for down, up, and optional matrix
    pub scale: [f32; 3],
    /// read: half [rows][4096], at a multiple of 16; may be missing
    pub seen: Option<Spot>,
    /// read: u8 [12582912], at a multiple of 16; may be missing. 2048 x 4096 in twelve-bit units
    pub matrix: Option<Spot>,
    /// read and written: u8 [256], at a multiple of 16
    pub state: Spot,
    /// read and written: u8 [419584], at a multiple of 16
    pub post: Spot,
    /// read and written: f32 [rows][4][2048], at a multiple of 16
    pub wide: Spot,
    /// read: half [4][2048], at a multiple of 16
    pub norm: Spot,
    /// read: u8 [3145728], at a multiple of 16. 256 x 8192 in twelve-bit units
    pub down: Spot,
    /// read: u8 [3145728], at a multiple of 16. 8192 x 256 in twelve-bit units
    pub up: Spot,
    /// read: half [4][8192], at a multiple of 16; may be missing
    pub block: Option<Spot>,
    /// written: half [rows][2048], at a multiple of 16
    pub hidden: Spot,
    /// read and written: f32 [rows][4], at a multiple of 4
    pub gains: Spot,
    /// read and written: f32 [590032], at a multiple of 16
    pub work: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenMixerTwelveOne {
    rows: i32,
    incoming: i32,
    scale: [f32; 3],
    seen: u64,
    matrix: u64,
    state: u64,
    post: u64,
    wide: u64,
    norm: u64,
    down: u64,
    up: u64,
    block: u64,
    hidden: u64,
    gains: u64,
    work: u64,
}
const _: () = assert!(size_of::<RawQwenMixerTwelveOne>() == 120 && std::mem::offset_of!(RawQwenMixerTwelveOne, work) == 112);

impl QwenMixerTwelveOne {
    pub const NAME: &'static str = "state_qwen_mixer_twelve_one";

    /// So many bytes `seen` has; none if the numbers make no size.
    pub fn seen_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(4096)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(8, &[whole(12582912)])
    }

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `post` has; none if the numbers make no size.
    pub fn post_bytes() -> Option<u64> {
        bytes(8, &[whole(419584)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(2048)])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(16, &[whole(4), whole(2048)])
    }

    /// So many bytes `down` has; none if the numbers make no size.
    pub fn down_bytes() -> Option<u64> {
        bytes(8, &[whole(3145728)])
    }

    /// So many bytes `up` has; none if the numbers make no size.
    pub fn up_bytes() -> Option<u64> {
        bytes(8, &[whole(3145728)])
    }

    /// So many bytes `block` has; none if the numbers make no size.
    pub fn block_bytes() -> Option<u64> {
        bytes(16, &[whole(4), whole(8192)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `gains` has; none if the numbers make no size.
    pub fn gains_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4)])
    }

    /// So many bytes `work` has; none if the numbers make no size.
    pub fn work_bytes() -> Option<u64> {
        bytes(32, &[whole(590032)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=16)?;
        range("incoming", &[self.incoming], 0..=1)?;
        self.seen.map_or(Ok(()), |spot| spot.takes("seen", Self::seen_bytes(self.rows), 16))?;
        self.matrix.map_or(Ok(()), |spot| spot.takes("matrix", Self::matrix_bytes(), 16))?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.post.takes("post", Self::post_bytes(), 16)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 16)?;
        self.norm.takes("norm", Self::norm_bytes(), 16)?;
        self.down.takes("down", Self::down_bytes(), 16)?;
        self.up.takes("up", Self::up_bytes(), 16)?;
        self.block.map_or(Ok(()), |spot| spot.takes("block", Self::block_bytes(), 16))?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.gains.takes("gains", Self::gains_bytes(self.rows), 4)?;
        self.work.takes("work", Self::work_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            self.seen.map(|spot| (Use::In, "seen", spot.first(Self::seen_bytes(self.rows)))),
            self.matrix.map(|spot| (Use::In, "matrix", spot.first(Self::matrix_bytes()))),
            Some((Use::InOut, "state", self.state.first(Self::state_bytes()))),
            Some((Use::InOut, "post", self.post.first(Self::post_bytes()))),
            Some((Use::InOut, "wide", self.wide.first(Self::wide_bytes(self.rows)))),
            Some((Use::In, "norm", self.norm.first(Self::norm_bytes()))),
            Some((Use::In, "down", self.down.first(Self::down_bytes()))),
            Some((Use::In, "up", self.up.first(Self::up_bytes()))),
            self.block.map(|spot| (Use::In, "block", spot.first(Self::block_bytes()))),
            Some((Use::Out, "hidden", self.hidden.first(Self::hidden_bytes(self.rows)))),
            Some((Use::InOut, "gains", self.gains.first(Self::gains_bytes(self.rows)))),
            Some((Use::InOut, "work", self.work.first(Self::work_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenMixerTwelveOne> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenMixerTwelveOne {
            rows: self.rows,
            incoming: self.incoming,
            scale: self.scale,
            seen: self.seen.map_or(Ok(0), |spot| ground.address(spot))?,
            matrix: self.matrix.map_or(Ok(0), |spot| ground.address(spot))?,
            state: ground.address(self.state)?,
            post: ground.address(self.post)?,
            wide: ground.address(self.wide)?,
            norm: ground.address(self.norm)?,
            down: ground.address(self.down)?,
            up: ground.address(self.up)?,
            block: self.block.map_or(Ok(0), |spot| ground.address(spot))?,
            hidden: ground.address(self.hidden)?,
            gains: ground.address(self.gains)?,
            work: ground.address(self.work)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_mixer_twelve_one)(&raw, queue) }, of.why)
    }
}

/// All of a state layer that comes before its experts, for up to sixteen rows of up to eight chats on one card, with the mixer behind it
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenDeltaOne {
    /// 1..=16
    pub rows: i32,
    /// 1..=64
    pub slots: i32,
    /// 0..=63
    pub which: [i32; 8],
    /// 0..=8
    pub counts: [i32; 8],
    /// 755712..=67108864. bytes from a chat's tapes to those of the next slot, a multiple of 16
    pub stride: i32,
    /// read and written: u8 [256], at a multiple of 16
    pub state: Spot,
    /// read and written: u8 [419584], at a multiple of 16
    pub post: Spot,
    /// read and written: half [rows][2048], at a multiple of 16
    pub hidden: Spot,
    /// read: half [12352][2048], at a multiple of 16
    pub matrix: Spot,
    /// read: half [8192][4], at a multiple of 16
    pub conv: Spot,
    /// read: half [32], at a multiple of 16
    pub decay: Spot,
    /// read: half [32], at a multiple of 16
    pub bias: Spot,
    /// read: half [128], at a multiple of 16
    pub norm: Spot,
    /// read: i32 [slots][4], at a multiple of 4
    pub pending: Spot,
    /// read and written: f32 [slots][32][128][128], at a multiple of 16
    pub before: Spot,
    /// read: half [slots][3][8192], at a multiple of 16
    pub tail: Spot,
    /// read and written: u8 [slots][stride], at a multiple of 16
    pub tapes: Spot,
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
    /// read and written: f32 [590032], at a multiple of 16
    pub mix_work: Spot,
    /// read and written: u32 [493632], at a multiple of 16
    pub work: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenDeltaOne {
    rows: i32,
    slots: i32,
    which: [i32; 8],
    counts: [i32; 8],
    stride: i32,
    state: u64,
    post: u64,
    hidden: u64,
    matrix: u64,
    conv: u64,
    decay: u64,
    bias: u64,
    norm: u64,
    pending: u64,
    before: u64,
    tail: u64,
    tapes: u64,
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
const _: () = assert!(size_of::<RawQwenDeltaOne>() == 256 && std::mem::offset_of!(RawQwenDeltaOne, work) == 248);

impl QwenDeltaOne {
    pub const NAME: &'static str = "state_qwen_delta_one";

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

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(16, &[whole(12352), whole(2048)])
    }

    /// So many bytes `conv` has; none if the numbers make no size.
    pub fn conv_bytes() -> Option<u64> {
        bytes(16, &[whole(8192), whole(4)])
    }

    /// So many bytes `decay` has; none if the numbers make no size.
    pub fn decay_bytes() -> Option<u64> {
        bytes(16, &[whole(32)])
    }

    /// So many bytes `bias` has; none if the numbers make no size.
    pub fn bias_bytes() -> Option<u64> {
        bytes(16, &[whole(32)])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(16, &[whole(128)])
    }

    /// So many bytes `pending` has; none if the numbers make no size.
    pub fn pending_bytes(slots: i32) -> Option<u64> {
        bytes(32, &[whole(slots), whole(4)])
    }

    /// So many bytes `before` has; none if the numbers make no size.
    pub fn before_bytes(slots: i32) -> Option<u64> {
        bytes(32, &[whole(slots), whole(32), whole(128), whole(128)])
    }

    /// So many bytes `tail` has; none if the numbers make no size.
    pub fn tail_bytes(slots: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(3), whole(8192)])
    }

    /// So many bytes `tapes` has; none if the numbers make no size.
    pub fn tapes_bytes(slots: i32, stride: i32) -> Option<u64> {
        bytes(8, &[whole(slots), whole(stride)])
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
        bytes(32, &[whole(493632)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=16)?;
        range("slots", &[self.slots], 1..=64)?;
        range("which", &self.which, 0..=63)?;
        range("counts", &self.counts, 0..=8)?;
        range("stride", &[self.stride], 755712..=67108864)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.post.takes("post", Self::post_bytes(), 16)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        self.conv.takes("conv", Self::conv_bytes(), 16)?;
        self.decay.takes("decay", Self::decay_bytes(), 16)?;
        self.bias.takes("bias", Self::bias_bytes(), 16)?;
        self.norm.takes("norm", Self::norm_bytes(), 16)?;
        self.pending.takes("pending", Self::pending_bytes(self.slots), 4)?;
        self.before.takes("before", Self::before_bytes(self.slots), 16)?;
        self.tail.takes("tail", Self::tail_bytes(self.slots), 16)?;
        self.tapes.takes("tapes", Self::tapes_bytes(self.slots, self.stride), 16)?;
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
            Some((Use::InOut, "hidden", self.hidden.first(Self::hidden_bytes(self.rows)))),
            Some((Use::In, "matrix", self.matrix.first(Self::matrix_bytes()))),
            Some((Use::In, "conv", self.conv.first(Self::conv_bytes()))),
            Some((Use::In, "decay", self.decay.first(Self::decay_bytes()))),
            Some((Use::In, "bias", self.bias.first(Self::bias_bytes()))),
            Some((Use::In, "norm", self.norm.first(Self::norm_bytes()))),
            Some((Use::In, "pending", self.pending.first(Self::pending_bytes(self.slots)))),
            Some((Use::InOut, "before", self.before.first(Self::before_bytes(self.slots)))),
            Some((Use::In, "tail", self.tail.first(Self::tail_bytes(self.slots)))),
            Some((Use::InOut, "tapes", self.tapes.first(Self::tapes_bytes(self.slots, self.stride)))),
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
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenDeltaOne> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenDeltaOne {
            rows: self.rows,
            slots: self.slots,
            which: self.which,
            counts: self.counts,
            stride: self.stride,
            state: ground.address(self.state)?,
            post: ground.address(self.post)?,
            hidden: ground.address(self.hidden)?,
            matrix: ground.address(self.matrix)?,
            conv: ground.address(self.conv)?,
            decay: ground.address(self.decay)?,
            bias: ground.address(self.bias)?,
            norm: ground.address(self.norm)?,
            pending: ground.address(self.pending)?,
            before: ground.address(self.before)?,
            tail: ground.address(self.tail)?,
            tapes: ground.address(self.tapes)?,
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

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_delta_one)(&raw, queue) }, of.why)
    }
}

/// All of a state layer that comes before its experts, with twelve-bit projection, output, and mixer weights, for up to sixteen rows of up to eight chats on one card, with the mixer behind it
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenDeltaTwelveOne {
    /// 1..=16
    pub rows: i32,
    /// 1..=64
    pub slots: i32,
    /// 0..=63
    pub which: [i32; 8],
    /// 0..=8
    pub counts: [i32; 8],
    /// 755712..=67108864. bytes from a chat's tapes to those of the next slot, a multiple of 16
    pub stride: i32,
    /// 2^(by - 3) for matrix, last, mix_down, and mix_up
    pub scale: [f32; 4],
    /// read and written: u8 [256], at a multiple of 16
    pub state: Spot,
    /// read and written: u8 [419584], at a multiple of 16
    pub post: Spot,
    /// read and written: half [rows][2048], at a multiple of 16
    pub hidden: Spot,
    /// read: u8 [37945344], at a multiple of 16. 12352 x 2048 in twelve-bit units
    pub matrix: Spot,
    /// read: half [8192][4], at a multiple of 16
    pub conv: Spot,
    /// read: half [32], at a multiple of 16
    pub decay: Spot,
    /// read: half [32], at a multiple of 16
    pub bias: Spot,
    /// read: half [128], at a multiple of 16
    pub norm: Spot,
    /// read: i32 [slots][4], at a multiple of 4
    pub pending: Spot,
    /// read and written: f32 [slots][32][128][128], at a multiple of 16
    pub before: Spot,
    /// read: half [slots][3][8192], at a multiple of 16
    pub tail: Spot,
    /// read and written: u8 [slots][stride], at a multiple of 16
    pub tapes: Spot,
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
    /// read and written: u32 [493632], at a multiple of 16
    pub work: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenDeltaTwelveOne {
    rows: i32,
    slots: i32,
    which: [i32; 8],
    counts: [i32; 8],
    stride: i32,
    scale: [f32; 4],
    state: u64,
    post: u64,
    hidden: u64,
    matrix: u64,
    conv: u64,
    decay: u64,
    bias: u64,
    norm: u64,
    pending: u64,
    before: u64,
    tail: u64,
    tapes: u64,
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
const _: () = assert!(size_of::<RawQwenDeltaTwelveOne>() == 272 && std::mem::offset_of!(RawQwenDeltaTwelveOne, work) == 264);

impl QwenDeltaTwelveOne {
    pub const NAME: &'static str = "state_qwen_delta_twelve_one";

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

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(8, &[whole(37945344)])
    }

    /// So many bytes `conv` has; none if the numbers make no size.
    pub fn conv_bytes() -> Option<u64> {
        bytes(16, &[whole(8192), whole(4)])
    }

    /// So many bytes `decay` has; none if the numbers make no size.
    pub fn decay_bytes() -> Option<u64> {
        bytes(16, &[whole(32)])
    }

    /// So many bytes `bias` has; none if the numbers make no size.
    pub fn bias_bytes() -> Option<u64> {
        bytes(16, &[whole(32)])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(16, &[whole(128)])
    }

    /// So many bytes `pending` has; none if the numbers make no size.
    pub fn pending_bytes(slots: i32) -> Option<u64> {
        bytes(32, &[whole(slots), whole(4)])
    }

    /// So many bytes `before` has; none if the numbers make no size.
    pub fn before_bytes(slots: i32) -> Option<u64> {
        bytes(32, &[whole(slots), whole(32), whole(128), whole(128)])
    }

    /// So many bytes `tail` has; none if the numbers make no size.
    pub fn tail_bytes(slots: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(3), whole(8192)])
    }

    /// So many bytes `tapes` has; none if the numbers make no size.
    pub fn tapes_bytes(slots: i32, stride: i32) -> Option<u64> {
        bytes(8, &[whole(slots), whole(stride)])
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
        bytes(32, &[whole(493632)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=16)?;
        range("slots", &[self.slots], 1..=64)?;
        range("which", &self.which, 0..=63)?;
        range("counts", &self.counts, 0..=8)?;
        range("stride", &[self.stride], 755712..=67108864)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.post.takes("post", Self::post_bytes(), 16)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        self.conv.takes("conv", Self::conv_bytes(), 16)?;
        self.decay.takes("decay", Self::decay_bytes(), 16)?;
        self.bias.takes("bias", Self::bias_bytes(), 16)?;
        self.norm.takes("norm", Self::norm_bytes(), 16)?;
        self.pending.takes("pending", Self::pending_bytes(self.slots), 4)?;
        self.before.takes("before", Self::before_bytes(self.slots), 16)?;
        self.tail.takes("tail", Self::tail_bytes(self.slots), 16)?;
        self.tapes.takes("tapes", Self::tapes_bytes(self.slots, self.stride), 16)?;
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
            Some((Use::InOut, "hidden", self.hidden.first(Self::hidden_bytes(self.rows)))),
            Some((Use::In, "matrix", self.matrix.first(Self::matrix_bytes()))),
            Some((Use::In, "conv", self.conv.first(Self::conv_bytes()))),
            Some((Use::In, "decay", self.decay.first(Self::decay_bytes()))),
            Some((Use::In, "bias", self.bias.first(Self::bias_bytes()))),
            Some((Use::In, "norm", self.norm.first(Self::norm_bytes()))),
            Some((Use::In, "pending", self.pending.first(Self::pending_bytes(self.slots)))),
            Some((Use::InOut, "before", self.before.first(Self::before_bytes(self.slots)))),
            Some((Use::In, "tail", self.tail.first(Self::tail_bytes(self.slots)))),
            Some((Use::InOut, "tapes", self.tapes.first(Self::tapes_bytes(self.slots, self.stride)))),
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
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenDeltaTwelveOne> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenDeltaTwelveOne {
            rows: self.rows,
            slots: self.slots,
            which: self.which,
            counts: self.counts,
            stride: self.stride,
            scale: self.scale,
            state: ground.address(self.state)?,
            post: ground.address(self.post)?,
            hidden: ground.address(self.hidden)?,
            matrix: ground.address(self.matrix)?,
            conv: ground.address(self.conv)?,
            decay: ground.address(self.decay)?,
            bias: ground.address(self.bias)?,
            norm: ground.address(self.norm)?,
            pending: ground.address(self.pending)?,
            before: ground.address(self.before)?,
            tail: ground.address(self.tail)?,
            tapes: ground.address(self.tapes)?,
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

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_delta_twelve_one)(&raw, queue) }, of.why)
    }
}

/// All of a state layer that comes before its experts, with twelve-bit projection, output, and mixer weights, for 9 to 64 rows of up to eight chats on one card, with the mixer behind it
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenDeltaWideTwelveOne {
    /// 9..=64
    pub rows: i32,
    /// 1..=64
    pub slots: i32,
    /// 0..=63
    pub which: [i32; 8],
    /// 0..=8
    pub counts: [i32; 8],
    /// 755712..=67108864. bytes from a chat's tapes to those of the next slot, a multiple of 16
    pub stride: i32,
    /// 2^(by - 3) for matrix, last, mix_down, and mix_up
    pub scale: [f32; 4],
    /// read and written: half [rows][2048], at a multiple of 16
    pub hidden: Spot,
    /// read: u8 [37945344], at a multiple of 16. 12352 x 2048 in twelve-bit units
    pub matrix: Spot,
    /// read: half [8192][4], at a multiple of 16
    pub conv: Spot,
    /// read: half [32], at a multiple of 16
    pub decay: Spot,
    /// read: half [32], at a multiple of 16
    pub bias: Spot,
    /// read: half [128], at a multiple of 16
    pub norm: Spot,
    /// read: i32 [slots][4], at a multiple of 4
    pub pending: Spot,
    /// read and written: f32 [slots][32][128][128], at a multiple of 16
    pub before: Spot,
    /// read: half [slots][3][8192], at a multiple of 16
    pub tail: Spot,
    /// read and written: u8 [slots][stride], at a multiple of 16
    pub tapes: Spot,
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
    /// work space: u8 [4734976], at a multiple of 256
    pub work: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenDeltaWideTwelveOne {
    rows: i32,
    slots: i32,
    which: [i32; 8],
    counts: [i32; 8],
    stride: i32,
    scale: [f32; 4],
    hidden: u64,
    matrix: u64,
    conv: u64,
    decay: u64,
    bias: u64,
    norm: u64,
    pending: u64,
    before: u64,
    tail: u64,
    tapes: u64,
    last: u64,
    wide: u64,
    mix_norm: u64,
    mix_down: u64,
    mix_up: u64,
    mix_block: u64,
    mixed: u64,
    gains: u64,
    work: u64,
}
const _: () = assert!(size_of::<RawQwenDeltaWideTwelveOne>() == 248 && std::mem::offset_of!(RawQwenDeltaWideTwelveOne, work) == 240);

impl QwenDeltaWideTwelveOne {
    pub const NAME: &'static str = "state_qwen_delta_wide_twelve_one";

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(8, &[whole(37945344)])
    }

    /// So many bytes `conv` has; none if the numbers make no size.
    pub fn conv_bytes() -> Option<u64> {
        bytes(16, &[whole(8192), whole(4)])
    }

    /// So many bytes `decay` has; none if the numbers make no size.
    pub fn decay_bytes() -> Option<u64> {
        bytes(16, &[whole(32)])
    }

    /// So many bytes `bias` has; none if the numbers make no size.
    pub fn bias_bytes() -> Option<u64> {
        bytes(16, &[whole(32)])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(16, &[whole(128)])
    }

    /// So many bytes `pending` has; none if the numbers make no size.
    pub fn pending_bytes(slots: i32) -> Option<u64> {
        bytes(32, &[whole(slots), whole(4)])
    }

    /// So many bytes `before` has; none if the numbers make no size.
    pub fn before_bytes(slots: i32) -> Option<u64> {
        bytes(32, &[whole(slots), whole(32), whole(128), whole(128)])
    }

    /// So many bytes `tail` has; none if the numbers make no size.
    pub fn tail_bytes(slots: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(3), whole(8192)])
    }

    /// So many bytes `tapes` has; none if the numbers make no size.
    pub fn tapes_bytes(slots: i32, stride: i32) -> Option<u64> {
        bytes(8, &[whole(slots), whole(stride)])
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
        bytes(8, &[whole(4734976)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 9..=64)?;
        range("slots", &[self.slots], 1..=64)?;
        range("which", &self.which, 0..=63)?;
        range("counts", &self.counts, 0..=8)?;
        range("stride", &[self.stride], 755712..=67108864)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        self.conv.takes("conv", Self::conv_bytes(), 16)?;
        self.decay.takes("decay", Self::decay_bytes(), 16)?;
        self.bias.takes("bias", Self::bias_bytes(), 16)?;
        self.norm.takes("norm", Self::norm_bytes(), 16)?;
        self.pending.takes("pending", Self::pending_bytes(self.slots), 4)?;
        self.before.takes("before", Self::before_bytes(self.slots), 16)?;
        self.tail.takes("tail", Self::tail_bytes(self.slots), 16)?;
        self.tapes.takes("tapes", Self::tapes_bytes(self.slots, self.stride), 16)?;
        self.last.takes("last", Self::last_bytes(), 16)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 16)?;
        self.mix_norm.takes("mix_norm", Self::mix_norm_bytes(), 16)?;
        self.mix_down.takes("mix_down", Self::mix_down_bytes(), 16)?;
        self.mix_up.takes("mix_up", Self::mix_up_bytes(), 16)?;
        self.mix_block.map_or(Ok(()), |spot| spot.takes("mix_block", Self::mix_block_bytes(), 16))?;
        self.mixed.map_or(Ok(()), |spot| spot.takes("mixed", Self::mixed_bytes(self.rows), 16))?;
        self.gains.takes("gains", Self::gains_bytes(self.rows), 4)?;
        self.work.takes("work", Self::work_bytes(), 256)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "hidden", self.hidden.first(Self::hidden_bytes(self.rows)))),
            Some((Use::In, "matrix", self.matrix.first(Self::matrix_bytes()))),
            Some((Use::In, "conv", self.conv.first(Self::conv_bytes()))),
            Some((Use::In, "decay", self.decay.first(Self::decay_bytes()))),
            Some((Use::In, "bias", self.bias.first(Self::bias_bytes()))),
            Some((Use::In, "norm", self.norm.first(Self::norm_bytes()))),
            Some((Use::In, "pending", self.pending.first(Self::pending_bytes(self.slots)))),
            Some((Use::InOut, "before", self.before.first(Self::before_bytes(self.slots)))),
            Some((Use::In, "tail", self.tail.first(Self::tail_bytes(self.slots)))),
            Some((Use::InOut, "tapes", self.tapes.first(Self::tapes_bytes(self.slots, self.stride)))),
            Some((Use::In, "last", self.last.first(Self::last_bytes()))),
            Some((Use::InOut, "wide", self.wide.first(Self::wide_bytes(self.rows)))),
            Some((Use::In, "mix_norm", self.mix_norm.first(Self::mix_norm_bytes()))),
            Some((Use::In, "mix_down", self.mix_down.first(Self::mix_down_bytes()))),
            Some((Use::In, "mix_up", self.mix_up.first(Self::mix_up_bytes()))),
            self.mix_block.map(|spot| (Use::In, "mix_block", spot.first(Self::mix_block_bytes()))),
            self.mixed.map(|spot| (Use::Out, "mixed", spot.first(Self::mixed_bytes(self.rows)))),
            Some((Use::InOut, "gains", self.gains.first(Self::gains_bytes(self.rows)))),
            Some((Use::Work, "work", self.work.first(Self::work_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenDeltaWideTwelveOne> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenDeltaWideTwelveOne {
            rows: self.rows,
            slots: self.slots,
            which: self.which,
            counts: self.counts,
            stride: self.stride,
            scale: self.scale,
            hidden: ground.address(self.hidden)?,
            matrix: ground.address(self.matrix)?,
            conv: ground.address(self.conv)?,
            decay: ground.address(self.decay)?,
            bias: ground.address(self.bias)?,
            norm: ground.address(self.norm)?,
            pending: ground.address(self.pending)?,
            before: ground.address(self.before)?,
            tail: ground.address(self.tail)?,
            tapes: ground.address(self.tapes)?,
            last: ground.address(self.last)?,
            wide: ground.address(self.wide)?,
            mix_norm: ground.address(self.mix_norm)?,
            mix_down: ground.address(self.mix_down)?,
            mix_up: ground.address(self.mix_up)?,
            mix_block: self.mix_block.map_or(Ok(0), |spot| ground.address(spot))?,
            mixed: self.mixed.map_or(Ok(0), |spot| ground.address(spot))?,
            gains: ground.address(self.gains)?,
            work: ground.address(self.work)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_delta_wide_twelve_one)(&raw, queue) }, of.why)
    }
}

/// Expand a Qwen4 twelve-bit matrix (standard, shared_up, or shared_down) to exact row-major FP16
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenOpenTwelve {
    /// 256..=12352. multiple of 8
    pub rows: i32,
    /// 256..=8192. multiple of 128
    pub cols: i32,
    /// 0..=2. 0=standard, 1=shared_up (512x2048), 2=shared_down (2048x512)
    pub layout: i32,
    /// 2^(by - 3)
    pub scale: f32,
    /// read: u8 [((rows * cols) * 3) / 2], at a multiple of 16
    pub codes: Spot,
    /// written: half [rows][cols], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenOpenTwelve {
    rows: i32,
    cols: i32,
    layout: i32,
    scale: f32,
    codes: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawQwenOpenTwelve>() == 32 && std::mem::offset_of!(RawQwenOpenTwelve, output) == 24);

impl QwenOpenTwelve {
    pub const NAME: &'static str = "state_qwen_open_twelve";

    /// So many bytes `codes` has; none if the numbers make no size.
    pub fn codes_bytes(rows: i32, cols: i32) -> Option<u64> {
        bytes(8, &[over(times(times(whole(rows), whole(cols)), whole(3)), whole(2))])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32, cols: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(cols)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 256..=12352)?;
        range("cols", &[self.cols], 256..=8192)?;
        range("layout", &[self.layout], 0..=2)?;
        self.codes.takes("codes", Self::codes_bytes(self.rows, self.cols), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows, self.cols), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "codes", self.codes.first(Self::codes_bytes(self.rows, self.cols))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows, self.cols))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenOpenTwelve> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenOpenTwelve {
            rows: self.rows,
            cols: self.cols,
            layout: self.layout,
            scale: self.scale,
            codes: ground.address(self.codes)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_open_twelve)(&raw, queue) }, of.why)
    }
}

/// Bring the rows of a chat's last written round that stayed into the states of all its state layers on one card
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenSettleOne {
    /// 1..=48
    pub layers: i32,
    /// 1..=64
    pub slots: i32,
    /// 0..=63
    pub slot: i32,
    /// 755712..=67108864
    pub stride: i32,
    /// read: i32 [slots][4], at a multiple of 4
    pub pending: Spot,
    /// read: u8 [layers][slots][stride], at a multiple of 16
    pub tapes: Spot,
    /// read and written: f32 [layers][slots][32][128][128], at a multiple of 16
    pub before: Spot,
    /// read and written: half [layers][slots][3][8192], at a multiple of 16
    pub tail: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenSettleOne {
    layers: i32,
    slots: i32,
    slot: i32,
    stride: i32,
    pending: u64,
    tapes: u64,
    before: u64,
    tail: u64,
}
const _: () = assert!(size_of::<RawQwenSettleOne>() == 48 && std::mem::offset_of!(RawQwenSettleOne, tail) == 40);

impl QwenSettleOne {
    pub const NAME: &'static str = "state_qwen_settle_one";

    /// So many bytes `pending` has; none if the numbers make no size.
    pub fn pending_bytes(slots: i32) -> Option<u64> {
        bytes(32, &[whole(slots), whole(4)])
    }

    /// So many bytes `tapes` has; none if the numbers make no size.
    pub fn tapes_bytes(layers: i32, slots: i32, stride: i32) -> Option<u64> {
        bytes(8, &[whole(layers), whole(slots), whole(stride)])
    }

    /// So many bytes `before` has; none if the numbers make no size.
    pub fn before_bytes(layers: i32, slots: i32) -> Option<u64> {
        bytes(32, &[whole(layers), whole(slots), whole(32), whole(128), whole(128)])
    }

    /// So many bytes `tail` has; none if the numbers make no size.
    pub fn tail_bytes(layers: i32, slots: i32) -> Option<u64> {
        bytes(16, &[whole(layers), whole(slots), whole(3), whole(8192)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("layers", &[self.layers], 1..=48)?;
        range("slots", &[self.slots], 1..=64)?;
        range("slot", &[self.slot], 0..=63)?;
        range("stride", &[self.stride], 755712..=67108864)?;
        self.pending.takes("pending", Self::pending_bytes(self.slots), 4)?;
        self.tapes.takes("tapes", Self::tapes_bytes(self.layers, self.slots, self.stride), 16)?;
        self.before.takes("before", Self::before_bytes(self.layers, self.slots), 16)?;
        self.tail.takes("tail", Self::tail_bytes(self.layers, self.slots), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "pending", self.pending.first(Self::pending_bytes(self.slots))),
            (Use::In, "tapes", self.tapes.first(Self::tapes_bytes(self.layers, self.slots, self.stride))),
            (Use::InOut, "before", self.before.first(Self::before_bytes(self.layers, self.slots))),
            (Use::InOut, "tail", self.tail.first(Self::tail_bytes(self.layers, self.slots))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenSettleOne> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenSettleOne {
            layers: self.layers,
            slots: self.slots,
            slot: self.slot,
            stride: self.stride,
            pending: ground.address(self.pending)?,
            tapes: ground.address(self.tapes)?,
            before: ground.address(self.before)?,
            tail: ground.address(self.tail)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_settle_one)(&raw, queue) }, of.why)
    }
}

/// What the n-grams of up to sixteen rows stand for on one card: all four streams' keys and the values
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenFeaturesOne {
    /// 1..=16
    pub rows: i32,
    /// 1..=64
    pub slots: i32,
    /// 0..=63
    pub which: [i32; 8],
    /// 0..=8
    pub counts: [i32; 8],
    /// 16..=67108864
    pub stride: i32,
    /// 0..=67108848
    pub first: i32,
    pub scale: f32,
    /// read: u8 [slots][stride], at a multiple of 16
    pub letters: Spot,
    /// read: half [8192][2048], at a multiple of 16
    pub key: Spot,
    /// read: half [2048][2048], at a multiple of 16
    pub value: Spot,
    /// written: f32 [rows][4][2048], at a multiple of 16
    pub keys: Spot,
    /// read and written: u8 [131328], at a multiple of 16
    pub mail: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenFeaturesOne {
    rows: i32,
    slots: i32,
    which: [i32; 8],
    counts: [i32; 8],
    stride: i32,
    first: i32,
    scale: f32,
    letters: u64,
    key: u64,
    value: u64,
    keys: u64,
    mail: u64,
}
const _: () = assert!(size_of::<RawQwenFeaturesOne>() == 128 && std::mem::offset_of!(RawQwenFeaturesOne, mail) == 120);

impl QwenFeaturesOne {
    pub const NAME: &'static str = "state_qwen_features_one";

    /// So many bytes `letters` has; none if the numbers make no size.
    pub fn letters_bytes(slots: i32, stride: i32) -> Option<u64> {
        bytes(8, &[whole(slots), whole(stride)])
    }

    /// So many bytes `key` has; none if the numbers make no size.
    pub fn key_bytes() -> Option<u64> {
        bytes(16, &[whole(8192), whole(2048)])
    }

    /// So many bytes `value` has; none if the numbers make no size.
    pub fn value_bytes() -> Option<u64> {
        bytes(16, &[whole(2048), whole(2048)])
    }

    /// So many bytes `keys` has; none if the numbers make no size.
    pub fn keys_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(2048)])
    }

    /// So many bytes `mail` has; none if the numbers make no size.
    pub fn mail_bytes() -> Option<u64> {
        bytes(8, &[whole(131328)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=16)?;
        range("slots", &[self.slots], 1..=64)?;
        range("which", &self.which, 0..=63)?;
        range("counts", &self.counts, 0..=8)?;
        range("stride", &[self.stride], 16..=67108864)?;
        range("first", &[self.first], 0..=67108848)?;
        self.letters.takes("letters", Self::letters_bytes(self.slots, self.stride), 16)?;
        self.key.takes("key", Self::key_bytes(), 16)?;
        self.value.takes("value", Self::value_bytes(), 16)?;
        self.keys.takes("keys", Self::keys_bytes(self.rows), 16)?;
        self.mail.takes("mail", Self::mail_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "letters", self.letters.first(Self::letters_bytes(self.slots, self.stride))),
            (Use::In, "key", self.key.first(Self::key_bytes())),
            (Use::In, "value", self.value.first(Self::value_bytes())),
            (Use::Out, "keys", self.keys.first(Self::keys_bytes(self.rows))),
            (Use::InOut, "mail", self.mail.first(Self::mail_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenFeaturesOne> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenFeaturesOne {
            rows: self.rows,
            slots: self.slots,
            which: self.which,
            counts: self.counts,
            stride: self.stride,
            first: self.first,
            scale: self.scale,
            letters: ground.address(self.letters)?,
            key: ground.address(self.key)?,
            value: ground.address(self.value)?,
            keys: ground.address(self.keys)?,
            mail: ground.address(self.mail)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_features_one)(&raw, queue) }, of.why)
    }
}

/// The n-gram update of up to sixteen rows on one card, behind the first layer's experts, and the mixer behind it
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenLexedOne {
    /// 1..=16
    pub rows: i32,
    /// 1..=64
    pub slots: i32,
    /// 0..=63
    pub which: [i32; 8],
    /// 0..=8
    pub counts: [i32; 8],
    /// read and written: u8 [256], at a multiple of 16
    pub state: Spot,
    /// read and written: u8 [419584], at a multiple of 16
    pub post: Spot,
    /// read and written: u8 [131328], at a multiple of 16
    pub mail: Spot,
    /// written: half [rows][2048], at a multiple of 16
    pub hidden: Spot,
    /// read: f32 [rows][4][2048], at a multiple of 16
    pub keys: Spot,
    /// read: half [4][2048], at a multiple of 16
    pub nk: Spot,
    /// read: half [4][2048], at a multiple of 16
    pub nq: Spot,
    /// read: half [4][2048], at a multiple of 16
    pub nc: Spot,
    /// read: half [8192][4], at a multiple of 16
    pub conv: Spot,
    /// read: half [slots][9][8192], at a multiple of 16
    pub past: Spot,
    /// read and written: half [slots][8][9][8192], at a multiple of 16
    pub history: Spot,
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
    /// read and written: f32 [rows][4], at a multiple of 4
    pub gains: Spot,
    /// read and written: f32 [590032], at a multiple of 16
    pub mix_work: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenLexedOne {
    rows: i32,
    slots: i32,
    which: [i32; 8],
    counts: [i32; 8],
    state: u64,
    post: u64,
    mail: u64,
    hidden: u64,
    keys: u64,
    nk: u64,
    nq: u64,
    nc: u64,
    conv: u64,
    past: u64,
    history: u64,
    wide: u64,
    mix_norm: u64,
    mix_down: u64,
    mix_up: u64,
    mix_block: u64,
    gains: u64,
    mix_work: u64,
}
const _: () = assert!(size_of::<RawQwenLexedOne>() == 216 && std::mem::offset_of!(RawQwenLexedOne, mix_work) == 208);

impl QwenLexedOne {
    pub const NAME: &'static str = "state_qwen_lexed_one";

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `post` has; none if the numbers make no size.
    pub fn post_bytes() -> Option<u64> {
        bytes(8, &[whole(419584)])
    }

    /// So many bytes `mail` has; none if the numbers make no size.
    pub fn mail_bytes() -> Option<u64> {
        bytes(8, &[whole(131328)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `keys` has; none if the numbers make no size.
    pub fn keys_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(2048)])
    }

    /// So many bytes `nk` has; none if the numbers make no size.
    pub fn nk_bytes() -> Option<u64> {
        bytes(16, &[whole(4), whole(2048)])
    }

    /// So many bytes `nq` has; none if the numbers make no size.
    pub fn nq_bytes() -> Option<u64> {
        bytes(16, &[whole(4), whole(2048)])
    }

    /// So many bytes `nc` has; none if the numbers make no size.
    pub fn nc_bytes() -> Option<u64> {
        bytes(16, &[whole(4), whole(2048)])
    }

    /// So many bytes `conv` has; none if the numbers make no size.
    pub fn conv_bytes() -> Option<u64> {
        bytes(16, &[whole(8192), whole(4)])
    }

    /// So many bytes `past` has; none if the numbers make no size.
    pub fn past_bytes(slots: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(9), whole(8192)])
    }

    /// So many bytes `history` has; none if the numbers make no size.
    pub fn history_bytes(slots: i32) -> Option<u64> {
        bytes(16, &[whole(slots), whole(8), whole(9), whole(8192)])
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

    /// So many bytes `gains` has; none if the numbers make no size.
    pub fn gains_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4)])
    }

    /// So many bytes `mix_work` has; none if the numbers make no size.
    pub fn mix_work_bytes() -> Option<u64> {
        bytes(32, &[whole(590032)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=16)?;
        range("slots", &[self.slots], 1..=64)?;
        range("which", &self.which, 0..=63)?;
        range("counts", &self.counts, 0..=8)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.post.takes("post", Self::post_bytes(), 16)?;
        self.mail.takes("mail", Self::mail_bytes(), 16)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.keys.takes("keys", Self::keys_bytes(self.rows), 16)?;
        self.nk.takes("nk", Self::nk_bytes(), 16)?;
        self.nq.takes("nq", Self::nq_bytes(), 16)?;
        self.nc.takes("nc", Self::nc_bytes(), 16)?;
        self.conv.takes("conv", Self::conv_bytes(), 16)?;
        self.past.takes("past", Self::past_bytes(self.slots), 16)?;
        self.history.takes("history", Self::history_bytes(self.slots), 16)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 16)?;
        self.mix_norm.takes("mix_norm", Self::mix_norm_bytes(), 16)?;
        self.mix_down.takes("mix_down", Self::mix_down_bytes(), 16)?;
        self.mix_up.takes("mix_up", Self::mix_up_bytes(), 16)?;
        self.mix_block.map_or(Ok(()), |spot| spot.takes("mix_block", Self::mix_block_bytes(), 16))?;
        self.gains.takes("gains", Self::gains_bytes(self.rows), 4)?;
        self.mix_work.takes("mix_work", Self::mix_work_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "state", self.state.first(Self::state_bytes()))),
            Some((Use::InOut, "post", self.post.first(Self::post_bytes()))),
            Some((Use::InOut, "mail", self.mail.first(Self::mail_bytes()))),
            Some((Use::Out, "hidden", self.hidden.first(Self::hidden_bytes(self.rows)))),
            Some((Use::In, "keys", self.keys.first(Self::keys_bytes(self.rows)))),
            Some((Use::In, "nk", self.nk.first(Self::nk_bytes()))),
            Some((Use::In, "nq", self.nq.first(Self::nq_bytes()))),
            Some((Use::In, "nc", self.nc.first(Self::nc_bytes()))),
            Some((Use::In, "conv", self.conv.first(Self::conv_bytes()))),
            Some((Use::In, "past", self.past.first(Self::past_bytes(self.slots)))),
            Some((Use::InOut, "history", self.history.first(Self::history_bytes(self.slots)))),
            Some((Use::InOut, "wide", self.wide.first(Self::wide_bytes(self.rows)))),
            Some((Use::In, "mix_norm", self.mix_norm.first(Self::mix_norm_bytes()))),
            Some((Use::In, "mix_down", self.mix_down.first(Self::mix_down_bytes()))),
            Some((Use::In, "mix_up", self.mix_up.first(Self::mix_up_bytes()))),
            self.mix_block.map(|spot| (Use::In, "mix_block", spot.first(Self::mix_block_bytes()))),
            Some((Use::InOut, "gains", self.gains.first(Self::gains_bytes(self.rows)))),
            Some((Use::InOut, "mix_work", self.mix_work.first(Self::mix_work_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenLexedOne> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenLexedOne {
            rows: self.rows,
            slots: self.slots,
            which: self.which,
            counts: self.counts,
            state: ground.address(self.state)?,
            post: ground.address(self.post)?,
            mail: ground.address(self.mail)?,
            hidden: ground.address(self.hidden)?,
            keys: ground.address(self.keys)?,
            nk: ground.address(self.nk)?,
            nq: ground.address(self.nq)?,
            nc: ground.address(self.nc)?,
            conv: ground.address(self.conv)?,
            past: ground.address(self.past)?,
            history: ground.address(self.history)?,
            wide: ground.address(self.wide)?,
            mix_norm: ground.address(self.mix_norm)?,
            mix_down: ground.address(self.mix_down)?,
            mix_up: ground.address(self.mix_up)?,
            mix_block: self.mix_block.map_or(Ok(0), |spot| ground.address(spot))?,
            gains: ground.address(self.gains)?,
            mix_work: ground.address(self.mix_work)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_lexed_one)(&raw, queue) }, of.why)
    }
}

/// Take expert sums while unpacking n-gram features for this chat
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenLexical {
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
    /// 0..=4095
    pub start: i32,
    /// read: f32 [rows][4], at a multiple of 4
    pub gains: Spot,
    /// 1..=8. rows at up to 8, one final boundary for longer reads
    pub keep: i32,
    /// 0.005126953125
    pub scale: f32,
    /// read: u8 [rows][16][128], at a multiple of 16. E4M3FN times scale, host lookup, bigrams then trigrams
    pub features: Spot,
    /// read: half [8192][2048], at a multiple of 16
    pub key: Spot,
    /// read: half [2048][2048], at a multiple of 16. one projection shared across streams
    pub value: Spot,
    /// read: half [4][2048], at a multiple of 16. d = dot(RMS(key*features,nk),RMS(wide,nq))/sqrt(2048) per stream
    pub nk: Spot,
    /// read: half [4][2048], at a multiple of 16
    pub nq: Spot,
    /// read: half [4][2048], at a multiple of 16. g = sigmoid(sign(d)*sqrt(max(abs(d),1e-6))) * value projection
    pub nc: Spot,
    /// read: half [8192][4], at a multiple of 16. taps -9,-6,-3,0 on RMS(g,nc)
    pub conv: Spot,
    /// read: half [9][8192], at a multiple of 16. oldest first, normalized values
    pub past: Spot,
    /// written: half [keep][9][8192], at a multiple of 16
    pub history: Spot,
    /// read and written: f32 [rows][4][2048], at a multiple of 4. add g + SiLU(depthwise conv)
    pub wide: Spot,
    /// work space: f32 [rows][(8192 * 3) + 2048], at a multiple of 4
    pub scratch: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenLexical {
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
    start: i32,
    gains: u64,
    keep: i32,
    scale: f32,
    features: u64,
    key: u64,
    value: u64,
    nk: u64,
    nq: u64,
    nc: u64,
    conv: u64,
    past: u64,
    history: u64,
    wide: u64,
    scratch: u64,
}
const _: () = assert!(size_of::<RawQwenLexical>() == 168 && std::mem::offset_of!(RawQwenLexical, scratch) == 160);

impl QwenLexical {
    pub const NAME: &'static str = "state_qwen_lexical";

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

    /// So many bytes `gains` has; none if the numbers make no size.
    pub fn gains_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4)])
    }

    /// So many bytes `features` has; none if the numbers make no size.
    pub fn features_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[whole(rows), whole(16), whole(128)])
    }

    /// So many bytes `key` has; none if the numbers make no size.
    pub fn key_bytes() -> Option<u64> {
        bytes(16, &[whole(8192), whole(2048)])
    }

    /// So many bytes `value` has; none if the numbers make no size.
    pub fn value_bytes() -> Option<u64> {
        bytes(16, &[whole(2048), whole(2048)])
    }

    /// So many bytes `nk` has; none if the numbers make no size.
    pub fn nk_bytes() -> Option<u64> {
        bytes(16, &[whole(4), whole(2048)])
    }

    /// So many bytes `nq` has; none if the numbers make no size.
    pub fn nq_bytes() -> Option<u64> {
        bytes(16, &[whole(4), whole(2048)])
    }

    /// So many bytes `nc` has; none if the numbers make no size.
    pub fn nc_bytes() -> Option<u64> {
        bytes(16, &[whole(4), whole(2048)])
    }

    /// So many bytes `conv` has; none if the numbers make no size.
    pub fn conv_bytes() -> Option<u64> {
        bytes(16, &[whole(8192), whole(4)])
    }

    /// So many bytes `past` has; none if the numbers make no size.
    pub fn past_bytes() -> Option<u64> {
        bytes(16, &[whole(9), whole(8192)])
    }

    /// So many bytes `history` has; none if the numbers make no size.
    pub fn history_bytes(keep: i32) -> Option<u64> {
        bytes(16, &[whole(keep), whole(9), whole(8192)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(2048)])
    }

    /// So many bytes `scratch` has; none if the numbers make no size.
    pub fn scratch_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), plus(times(whole(8192), whole(3)), whole(2048))])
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
        range("start", &[self.start], 0..=4095)?;
        self.gains.takes("gains", Self::gains_bytes(self.rows), 4)?;
        range("keep", &[self.keep], 1..=8)?;
        self.features.takes("features", Self::features_bytes(self.rows), 16)?;
        self.key.takes("key", Self::key_bytes(), 16)?;
        self.value.takes("value", Self::value_bytes(), 16)?;
        self.nk.takes("nk", Self::nk_bytes(), 16)?;
        self.nq.takes("nq", Self::nq_bytes(), 16)?;
        self.nc.takes("nc", Self::nc_bytes(), 16)?;
        self.conv.takes("conv", Self::conv_bytes(), 16)?;
        self.past.takes("past", Self::past_bytes(), 16)?;
        self.history.takes("history", Self::history_bytes(self.keep), 16)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 4)?;
        self.scratch.takes("scratch", Self::scratch_bytes(self.rows), 4)?;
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
            Some((Use::In, "gains", self.gains.first(Self::gains_bytes(self.rows)))),
            Some((Use::In, "features", self.features.first(Self::features_bytes(self.rows)))),
            Some((Use::In, "key", self.key.first(Self::key_bytes()))),
            Some((Use::In, "value", self.value.first(Self::value_bytes()))),
            Some((Use::In, "nk", self.nk.first(Self::nk_bytes()))),
            Some((Use::In, "nq", self.nq.first(Self::nq_bytes()))),
            Some((Use::In, "nc", self.nc.first(Self::nc_bytes()))),
            Some((Use::In, "conv", self.conv.first(Self::conv_bytes()))),
            Some((Use::In, "past", self.past.first(Self::past_bytes()))),
            Some((Use::Out, "history", self.history.first(Self::history_bytes(self.keep)))),
            Some((Use::InOut, "wide", self.wide.first(Self::wide_bytes(self.rows)))),
            Some((Use::Work, "scratch", self.scratch.first(Self::scratch_bytes(self.rows)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenLexical> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenLexical {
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
            start: self.start,
            gains: ground.address(self.gains)?,
            keep: self.keep,
            scale: self.scale,
            features: ground.address(self.features)?,
            key: ground.address(self.key)?,
            value: ground.address(self.value)?,
            nk: ground.address(self.nk)?,
            nq: ground.address(self.nq)?,
            nc: ground.address(self.nc)?,
            conv: ground.address(self.conv)?,
            past: ground.address(self.past)?,
            history: ground.address(self.history)?,
            wide: ground.address(self.wide)?,
            scratch: ground.address(self.scratch)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_lexical)(&raw, queue) }, of.why)
    }
}

/// Expand all 24 Engram features of a prompt without padding
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlashReadRows {
    /// 7..=4092
    pub rows: i32,
    /// read: u8 [rows][24][264], at a multiple of 8
    pub features: Spot,
    /// written: half [rows][6144], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawFlashReadRows {
    rows: i32,
    features: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawFlashReadRows>() == 24 && std::mem::offset_of!(RawFlashReadRows, output) == 16);

impl FlashReadRows {
    pub const NAME: &'static str = "state_flash_read_rows";

    /// So many bytes `features` has; none if the numbers make no size.
    pub fn features_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[whole(rows), whole(24), whole(264)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(6144)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 7..=4092)?;
        self.features.takes("features", Self::features_bytes(self.rows), 8)?;
        self.output.takes("output", Self::output_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "features", self.features.first(Self::features_bytes(self.rows))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawFlashReadRows> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawFlashReadRows {
            rows: self.rows,
            features: ground.address(self.features)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.flash_read_rows)(&raw, queue) }, of.why)
    }
}

/// Apply Engram directly from the four independent quarters in exchange memory
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlashReadGate {
    /// 1..=4092
    pub rows: i32,
    /// read: half [4][rows][6400], at a multiple of 4
    pub vectors: Spot,
    /// read: f32 [4][5120], at a multiple of 8
    pub weight: Spot,
    /// read and written: f32 [rows][4][5120], at a multiple of 8
    pub wide: Spot,
}

#[repr(C)]
pub(crate) struct RawFlashReadGate {
    rows: i32,
    vectors: u64,
    weight: u64,
    wide: u64,
}
const _: () = assert!(size_of::<RawFlashReadGate>() == 32 && std::mem::offset_of!(RawFlashReadGate, wide) == 24);

impl FlashReadGate {
    pub const NAME: &'static str = "state_flash_read_gate";

    /// So many bytes `vectors` has; none if the numbers make no size.
    pub fn vectors_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(4), whole(rows), whole(6400)])
    }

    /// So many bytes `weight` has; none if the numbers make no size.
    pub fn weight_bytes() -> Option<u64> {
        bytes(32, &[whole(4), whole(5120)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(5120)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4092)?;
        self.vectors.takes("vectors", Self::vectors_bytes(self.rows), 4)?;
        self.weight.takes("weight", Self::weight_bytes(), 8)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 8)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "vectors", self.vectors.first(Self::vectors_bytes(self.rows))),
            (Use::In, "weight", self.weight.first(Self::weight_bytes())),
            (Use::InOut, "wide", self.wide.first(Self::wide_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawFlashReadGate> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawFlashReadGate {
            rows: self.rows,
            vectors: ground.address(self.vectors)?,
            weight: ground.address(self.weight)?,
            wide: ground.address(self.wide)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.flash_read_gate)(&raw, queue) }, of.why)
    }
}

/// Fold of 24 products and the squares in twenty pieces
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlashReadFold {
    /// 1..=4092
    pub rows: i32,
    /// read: f32 [rows][4][5120], at a multiple of 8
    pub wide: Spot,
    /// read: u8 [1976832], at a multiple of 256
    pub matrix: Spot,
    /// written: f32 [rows][20][24], at a multiple of 8
    pub dots: Spot,
    /// written: f32 [rows][20], at a multiple of 4
    pub squares: Spot,
}

#[repr(C)]
pub(crate) struct RawFlashReadFold {
    rows: i32,
    wide: u64,
    matrix: u64,
    dots: u64,
    squares: u64,
}
const _: () = assert!(size_of::<RawFlashReadFold>() == 40 && std::mem::offset_of!(RawFlashReadFold, squares) == 32);

impl FlashReadFold {
    pub const NAME: &'static str = "state_flash_read_fold";

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(5120)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(8, &[whole(1976832)])
    }

    /// So many bytes `dots` has; none if the numbers make no size.
    pub fn dots_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(20), whole(24)])
    }

    /// So many bytes `squares` has; none if the numbers make no size.
    pub fn squares_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(20)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4092)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 8)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 256)?;
        self.dots.takes("dots", Self::dots_bytes(self.rows), 8)?;
        self.squares.takes("squares", Self::squares_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "wide", self.wide.first(Self::wide_bytes(self.rows))),
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes())),
            (Use::Out, "dots", self.dots.first(Self::dots_bytes(self.rows))),
            (Use::Out, "squares", self.squares.first(Self::squares_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawFlashReadFold> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawFlashReadFold {
            rows: self.rows,
            wide: ground.address(self.wide)?,
            matrix: ground.address(self.matrix)?,
            dots: ground.address(self.dots)?,
            squares: ground.address(self.squares)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.flash_read_fold)(&raw, queue) }, of.why)
    }
}

/// Expand residuals and fold the resulting streams in the same register order
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlashReadUpdate {
    /// 1..=4092
    pub rows: i32,
    /// read: f32 [rows][20], at a multiple of 16
    pub mix: Spot,
    /// read: half [rows][5120], at a multiple of 8
    pub result: Spot,
    /// read and written: f32 [rows][4][5120], at a multiple of 16
    pub wide: Spot,
    /// read: u8 [1976832], at a multiple of 256
    pub matrix: Spot,
    /// written: f32 [rows][20][24], at a multiple of 8
    pub dots: Spot,
    /// written: f32 [rows][20], at a multiple of 4
    pub squares: Spot,
}

#[repr(C)]
pub(crate) struct RawFlashReadUpdate {
    rows: i32,
    mix: u64,
    result: u64,
    wide: u64,
    matrix: u64,
    dots: u64,
    squares: u64,
}
const _: () = assert!(size_of::<RawFlashReadUpdate>() == 56 && std::mem::offset_of!(RawFlashReadUpdate, squares) == 48);

impl FlashReadUpdate {
    pub const NAME: &'static str = "state_flash_read_update";

    /// So many bytes `mix` has; none if the numbers make no size.
    pub fn mix_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(20)])
    }

    /// So many bytes `result` has; none if the numbers make no size.
    pub fn result_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(5120)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(8, &[whole(1976832)])
    }

    /// So many bytes `dots` has; none if the numbers make no size.
    pub fn dots_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(20), whole(24)])
    }

    /// So many bytes `squares` has; none if the numbers make no size.
    pub fn squares_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(20)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4092)?;
        self.mix.takes("mix", Self::mix_bytes(self.rows), 16)?;
        self.result.takes("result", Self::result_bytes(self.rows), 8)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 256)?;
        self.dots.takes("dots", Self::dots_bytes(self.rows), 8)?;
        self.squares.takes("squares", Self::squares_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "mix", self.mix.first(Self::mix_bytes(self.rows))),
            (Use::In, "result", self.result.first(Self::result_bytes(self.rows))),
            (Use::InOut, "wide", self.wide.first(Self::wide_bytes(self.rows))),
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes())),
            (Use::Out, "dots", self.dots.first(Self::dots_bytes(self.rows))),
            (Use::Out, "squares", self.squares.first(Self::squares_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawFlashReadUpdate> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawFlashReadUpdate {
            rows: self.rows,
            mix: ground.address(self.mix)?,
            result: ground.address(self.result)?,
            wide: ground.address(self.wide)?,
            matrix: ground.address(self.matrix)?,
            dots: ground.address(self.dots)?,
            squares: ground.address(self.squares)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.flash_read_update)(&raw, queue) }, of.why)
    }
}

/// Read with previous pre while solving the new Sinkhorn matrix
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlashReadMix {
    /// 1..=4092
    pub rows: i32,
    /// read: f32 [rows][4][5120], at a multiple of 16
    pub wide: Spot,
    /// read: u8 [1976832], at a multiple of 256
    pub matrix: Spot,
    /// read: f32 [rows][20][24], at a multiple of 8
    pub dots: Spot,
    /// read: f32 [rows][20], at a multiple of 4
    pub squares: Spot,
    /// read and written: f32 [rows][4], at a multiple of 16
    pub pre: Spot,
    /// written: f32 [rows][20], at a multiple of 16
    pub mix: Spot,
    /// written: half [rows][5120], at a multiple of 8
    pub hidden: Spot,
}

#[repr(C)]
pub(crate) struct RawFlashReadMix {
    rows: i32,
    wide: u64,
    matrix: u64,
    dots: u64,
    squares: u64,
    pre: u64,
    mix: u64,
    hidden: u64,
}
const _: () = assert!(size_of::<RawFlashReadMix>() == 64 && std::mem::offset_of!(RawFlashReadMix, hidden) == 56);

impl FlashReadMix {
    pub const NAME: &'static str = "state_flash_read_mix";

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(5120)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(8, &[whole(1976832)])
    }

    /// So many bytes `dots` has; none if the numbers make no size.
    pub fn dots_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(20), whole(24)])
    }

    /// So many bytes `squares` has; none if the numbers make no size.
    pub fn squares_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(20)])
    }

    /// So many bytes `pre` has; none if the numbers make no size.
    pub fn pre_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4)])
    }

    /// So many bytes `mix` has; none if the numbers make no size.
    pub fn mix_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(20)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4092)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 256)?;
        self.dots.takes("dots", Self::dots_bytes(self.rows), 8)?;
        self.squares.takes("squares", Self::squares_bytes(self.rows), 4)?;
        self.pre.takes("pre", Self::pre_bytes(self.rows), 16)?;
        self.mix.takes("mix", Self::mix_bytes(self.rows), 16)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 8)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "wide", self.wide.first(Self::wide_bytes(self.rows))),
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes())),
            (Use::In, "dots", self.dots.first(Self::dots_bytes(self.rows))),
            (Use::In, "squares", self.squares.first(Self::squares_bytes(self.rows))),
            (Use::InOut, "pre", self.pre.first(Self::pre_bytes(self.rows))),
            (Use::Out, "mix", self.mix.first(Self::mix_bytes(self.rows))),
            (Use::Out, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawFlashReadMix> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawFlashReadMix {
            rows: self.rows,
            wide: ground.address(self.wide)?,
            matrix: ground.address(self.matrix)?,
            dots: ground.address(self.dots)?,
            squares: ground.address(self.squares)?,
            pre: ground.address(self.pre)?,
            mix: ground.address(self.mix)?,
            hidden: ground.address(self.hidden)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.flash_read_mix)(&raw, queue) }, of.why)
    }
}

/// Mix an owned quarter and post its normalized rows to all four projection inputs
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlashReadPost {
    /// 1..=1023
    pub rows: i32,
    /// read: f32 [rows][4][5120], at a multiple of 16
    pub wide: Spot,
    /// read: u8 [1976832], at a multiple of 256
    pub matrix: Spot,
    /// read: f32 [rows][20][24], at a multiple of 8
    pub dots: Spot,
    /// read: f32 [rows][20], at a multiple of 4
    pub squares: Spot,
    /// read and written: f32 [rows][4], at a multiple of 16
    pub pre: Spot,
    /// written: f32 [rows][20], at a multiple of 16
    pub mix: Spot,
    /// read and written: half [rows][5120], at a multiple of 16
    pub dst0: Spot,
    /// read and written: half [rows][5120], at a multiple of 16
    pub dst1: Spot,
    /// read and written: half [rows][5120], at a multiple of 16
    pub dst2: Spot,
    /// read and written: half [rows][5120], at a multiple of 16
    pub dst3: Spot,
}

#[repr(C)]
pub(crate) struct RawFlashReadPost {
    rows: i32,
    wide: u64,
    matrix: u64,
    dots: u64,
    squares: u64,
    pre: u64,
    mix: u64,
    dst0: u64,
    dst1: u64,
    dst2: u64,
    dst3: u64,
}
const _: () = assert!(size_of::<RawFlashReadPost>() == 88 && std::mem::offset_of!(RawFlashReadPost, dst3) == 80);

impl FlashReadPost {
    pub const NAME: &'static str = "state_flash_read_post";

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(5120)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(8, &[whole(1976832)])
    }

    /// So many bytes `dots` has; none if the numbers make no size.
    pub fn dots_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(20), whole(24)])
    }

    /// So many bytes `squares` has; none if the numbers make no size.
    pub fn squares_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(20)])
    }

    /// So many bytes `pre` has; none if the numbers make no size.
    pub fn pre_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4)])
    }

    /// So many bytes `mix` has; none if the numbers make no size.
    pub fn mix_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(20)])
    }

    /// So many bytes `dst0` has; none if the numbers make no size.
    pub fn dst0_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `dst1` has; none if the numbers make no size.
    pub fn dst1_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `dst2` has; none if the numbers make no size.
    pub fn dst2_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `dst3` has; none if the numbers make no size.
    pub fn dst3_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=1023)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 256)?;
        self.dots.takes("dots", Self::dots_bytes(self.rows), 8)?;
        self.squares.takes("squares", Self::squares_bytes(self.rows), 4)?;
        self.pre.takes("pre", Self::pre_bytes(self.rows), 16)?;
        self.mix.takes("mix", Self::mix_bytes(self.rows), 16)?;
        self.dst0.takes("dst0", Self::dst0_bytes(self.rows), 16)?;
        self.dst1.takes("dst1", Self::dst1_bytes(self.rows), 16)?;
        self.dst2.takes("dst2", Self::dst2_bytes(self.rows), 16)?;
        self.dst3.takes("dst3", Self::dst3_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "wide", self.wide.first(Self::wide_bytes(self.rows))),
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes())),
            (Use::In, "dots", self.dots.first(Self::dots_bytes(self.rows))),
            (Use::In, "squares", self.squares.first(Self::squares_bytes(self.rows))),
            (Use::InOut, "pre", self.pre.first(Self::pre_bytes(self.rows))),
            (Use::Out, "mix", self.mix.first(Self::mix_bytes(self.rows))),
            (Use::InOut, "dst0", self.dst0.first(Self::dst0_bytes(self.rows))),
            (Use::InOut, "dst1", self.dst1.first(Self::dst1_bytes(self.rows))),
            (Use::InOut, "dst2", self.dst2.first(Self::dst2_bytes(self.rows))),
            (Use::InOut, "dst3", self.dst3.first(Self::dst3_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawFlashReadPost> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawFlashReadPost {
            rows: self.rows,
            wide: ground.address(self.wide)?,
            matrix: ground.address(self.matrix)?,
            dots: ground.address(self.dots)?,
            squares: ground.address(self.squares)?,
            pre: ground.address(self.pre)?,
            mix: ground.address(self.mix)?,
            dst0: ground.address(self.dst0)?,
            dst1: ground.address(self.dst1)?,
            dst2: ground.address(self.dst2)?,
            dst3: ground.address(self.dst3)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.flash_read_post)(&raw, queue) }, of.why)
    }
}

/// Expand a reduced update into four FP32 streams
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlashReadWrite {
    /// 1..=4092
    pub rows: i32,
    /// read: f32 [rows][20], at a multiple of 16
    pub mix: Spot,
    /// read: half [rows][5120], at a multiple of 8
    pub result: Spot,
    /// read and written: f32 [rows][4][5120], at a multiple of 16
    pub wide: Spot,
}

#[repr(C)]
pub(crate) struct RawFlashReadWrite {
    rows: i32,
    mix: u64,
    result: u64,
    wide: u64,
}
const _: () = assert!(size_of::<RawFlashReadWrite>() == 32 && std::mem::offset_of!(RawFlashReadWrite, wide) == 24);

impl FlashReadWrite {
    pub const NAME: &'static str = "state_flash_read_write";

    /// So many bytes `mix` has; none if the numbers make no size.
    pub fn mix_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(20)])
    }

    /// So many bytes `result` has; none if the numbers make no size.
    pub fn result_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(5120)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4092)?;
        self.mix.takes("mix", Self::mix_bytes(self.rows), 16)?;
        self.result.takes("result", Self::result_bytes(self.rows), 8)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "mix", self.mix.first(Self::mix_bytes(self.rows))),
            (Use::In, "result", self.result.first(Self::result_bytes(self.rows))),
            (Use::InOut, "wide", self.wide.first(Self::wide_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawFlashReadWrite> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawFlashReadWrite {
            rows: self.rows,
            mix: ground.address(self.mix)?,
            result: ground.address(self.result)?,
            wide: ground.address(self.wide)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.flash_read_write)(&raw, queue) }, of.why)
    }
}

/// Store only the last 256 prompt taps as FP16 at the served scale
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlashReadTap {
    /// 1..=4092
    pub rows: i32,
    /// read: f32 [rows][4][5120], at a multiple of 16
    pub wide: Spot,
    /// read and written: half [rows][5120], at a multiple of 8
    pub tap: Spot,
}

#[repr(C)]
pub(crate) struct RawFlashReadTap {
    rows: i32,
    wide: u64,
    tap: u64,
}
const _: () = assert!(size_of::<RawFlashReadTap>() == 24 && std::mem::offset_of!(RawFlashReadTap, tap) == 16);

impl FlashReadTap {
    pub const NAME: &'static str = "state_flash_read_tap";

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(5120)])
    }

    /// So many bytes `tap` has; none if the numbers make no size.
    pub fn tap_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4092)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 16)?;
        self.tap.takes("tap", Self::tap_bytes(self.rows), 8)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "wide", self.wide.first(Self::wide_bytes(self.rows))),
            (Use::InOut, "tap", self.tap.first(Self::tap_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawFlashReadTap> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawFlashReadTap {
            rows: self.rows,
            wide: ground.address(self.wide)?,
            tap: ground.address(self.tap)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.flash_read_tap)(&raw, queue) }, of.why)
    }
}

/// Walk a prompt in groups of eight rows on each local value head
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenLongDelta {
    /// 0..=3
    pub rank: i32,
    /// 2..=4
    pub cards: i32,
    /// 1024..=4096
    pub rows: i32,
    /// 1..=1
    pub keep: i32,
    /// read: half [rows][12352 / cards], at a multiple of 16
    pub projected: Spot,
    /// read: half [8192][4], at a multiple of 16
    pub conv: Spot,
    /// read: half [32 / cards], at a multiple of 16
    pub decay: Spot,
    /// read: half [32 / cards], at a multiple of 16
    pub bias: Spot,
    /// read: half [128], at a multiple of 16
    pub norm: Spot,
    /// read: half [3][8192 / cards], at a multiple of 16
    pub past: Spot,
    /// read: f32 [32 / cards][128][128], at a multiple of 4
    pub before: Spot,
    /// written: half [keep][3][8192 / cards], at a multiple of 16
    pub history: Spot,
    /// written: f32 [keep][32 / cards][128][128], at a multiple of 4
    pub matrices: Spot,
    /// written: half [rows][4096 / cards], at a multiple of 16
    pub output: Spot,
    /// work space: f32 [rows][8192 / cards], at a multiple of 16
    pub scratch: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenLongDelta {
    rank: i32,
    cards: i32,
    rows: i32,
    keep: i32,
    projected: u64,
    conv: u64,
    decay: u64,
    bias: u64,
    norm: u64,
    past: u64,
    before: u64,
    history: u64,
    matrices: u64,
    output: u64,
    scratch: u64,
}
const _: () = assert!(size_of::<RawQwenLongDelta>() == 104 && std::mem::offset_of!(RawQwenLongDelta, scratch) == 96);

impl QwenLongDelta {
    pub const NAME: &'static str = "state_qwen_long_delta";

    /// So many bytes `projected` has; none if the numbers make no size.
    pub fn projected_bytes(rows: i32, cards: i32) -> Option<u64> {
        bytes(16, &[whole(rows), over(whole(12352), whole(cards))])
    }

    /// So many bytes `conv` has; none if the numbers make no size.
    pub fn conv_bytes() -> Option<u64> {
        bytes(16, &[whole(8192), whole(4)])
    }

    /// So many bytes `decay` has; none if the numbers make no size.
    pub fn decay_bytes(cards: i32) -> Option<u64> {
        bytes(16, &[over(whole(32), whole(cards))])
    }

    /// So many bytes `bias` has; none if the numbers make no size.
    pub fn bias_bytes(cards: i32) -> Option<u64> {
        bytes(16, &[over(whole(32), whole(cards))])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(16, &[whole(128)])
    }

    /// So many bytes `past` has; none if the numbers make no size.
    pub fn past_bytes(cards: i32) -> Option<u64> {
        bytes(16, &[whole(3), over(whole(8192), whole(cards))])
    }

    /// So many bytes `before` has; none if the numbers make no size.
    pub fn before_bytes(cards: i32) -> Option<u64> {
        bytes(32, &[over(whole(32), whole(cards)), whole(128), whole(128)])
    }

    /// So many bytes `history` has; none if the numbers make no size.
    pub fn history_bytes(keep: i32, cards: i32) -> Option<u64> {
        bytes(16, &[whole(keep), whole(3), over(whole(8192), whole(cards))])
    }

    /// So many bytes `matrices` has; none if the numbers make no size.
    pub fn matrices_bytes(keep: i32, cards: i32) -> Option<u64> {
        bytes(32, &[whole(keep), over(whole(32), whole(cards)), whole(128), whole(128)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32, cards: i32) -> Option<u64> {
        bytes(16, &[whole(rows), over(whole(4096), whole(cards))])
    }

    /// So many bytes `scratch` has; none if the numbers make no size.
    pub fn scratch_bytes(rows: i32, cards: i32) -> Option<u64> {
        bytes(32, &[whole(rows), over(whole(8192), whole(cards))])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 2..=4)?;
        range("rows", &[self.rows], 1024..=4096)?;
        range("keep", &[self.keep], 1..=1)?;
        self.projected.takes("projected", Self::projected_bytes(self.rows, self.cards), 16)?;
        self.conv.takes("conv", Self::conv_bytes(), 16)?;
        self.decay.takes("decay", Self::decay_bytes(self.cards), 16)?;
        self.bias.takes("bias", Self::bias_bytes(self.cards), 16)?;
        self.norm.takes("norm", Self::norm_bytes(), 16)?;
        self.past.takes("past", Self::past_bytes(self.cards), 16)?;
        self.before.takes("before", Self::before_bytes(self.cards), 4)?;
        self.history.takes("history", Self::history_bytes(self.keep, self.cards), 16)?;
        self.matrices.takes("matrices", Self::matrices_bytes(self.keep, self.cards), 4)?;
        self.output.takes("output", Self::output_bytes(self.rows, self.cards), 16)?;
        self.scratch.takes("scratch", Self::scratch_bytes(self.rows, self.cards), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "projected", self.projected.first(Self::projected_bytes(self.rows, self.cards))),
            (Use::In, "conv", self.conv.first(Self::conv_bytes())),
            (Use::In, "decay", self.decay.first(Self::decay_bytes(self.cards))),
            (Use::In, "bias", self.bias.first(Self::bias_bytes(self.cards))),
            (Use::In, "norm", self.norm.first(Self::norm_bytes())),
            (Use::In, "past", self.past.first(Self::past_bytes(self.cards))),
            (Use::In, "before", self.before.first(Self::before_bytes(self.cards))),
            (Use::Out, "history", self.history.first(Self::history_bytes(self.keep, self.cards))),
            (Use::Out, "matrices", self.matrices.first(Self::matrices_bytes(self.keep, self.cards))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows, self.cards))),
            (Use::Work, "scratch", self.scratch.first(Self::scratch_bytes(self.rows, self.cards))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenLongDelta> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenLongDelta {
            rank: self.rank,
            cards: self.cards,
            rows: self.rows,
            keep: self.keep,
            projected: ground.address(self.projected)?,
            conv: ground.address(self.conv)?,
            decay: ground.address(self.decay)?,
            bias: ground.address(self.bias)?,
            norm: ground.address(self.norm)?,
            past: ground.address(self.past)?,
            before: ground.address(self.before)?,
            history: ground.address(self.history)?,
            matrices: ground.address(self.matrices)?,
            output: ground.address(self.output)?,
            scratch: ground.address(self.scratch)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_long_delta)(&raw, queue) }, of.why)
    }
}

/// Project the owned rows, their nine neighbours and the next history
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenLongLexical {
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
    /// 1024..=4096
    pub rows: i32,
    /// 0..=0
    pub start: i32,
    /// read: f32 [rows][4], at a multiple of 4
    pub gains: Spot,
    /// 1..=1
    pub keep: i32,
    /// 0.005126953125
    pub scale: f32,
    /// read: u8 [rows][16][128], at a multiple of 16. E4M3FN times scale, host lookup, bigrams then trigrams
    pub features: Spot,
    /// read: half [8192][2048], at a multiple of 16
    pub key: Spot,
    /// read: half [2048][2048], at a multiple of 16. one projection shared across streams
    pub value: Spot,
    /// read: half [4][2048], at a multiple of 16. d = dot(RMS(key*features,nk),RMS(wide,nq))/sqrt(2048) per stream
    pub nk: Spot,
    /// read: half [4][2048], at a multiple of 16
    pub nq: Spot,
    /// read: half [4][2048], at a multiple of 16. g = sigmoid(sign(d)*sqrt(max(abs(d),1e-6))) * value projection
    pub nc: Spot,
    /// read: half [8192][4], at a multiple of 16. taps -9,-6,-3,0 on RMS(g,nc)
    pub conv: Spot,
    /// read: half [9][8192], at a multiple of 16. oldest first, normalized values
    pub past: Spot,
    /// written: half [keep][9][8192], at a multiple of 16
    pub history: Spot,
    /// read and written: f32 [rows][4][2048], at a multiple of 4. add g + SiLU(depthwise conv)
    pub wide: Spot,
    /// work space: f32 [rows][(8192 * 3) + 2048], at a multiple of 4
    pub scratch: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenLongLexical {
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
    start: i32,
    gains: u64,
    keep: i32,
    scale: f32,
    features: u64,
    key: u64,
    value: u64,
    nk: u64,
    nq: u64,
    nc: u64,
    conv: u64,
    past: u64,
    history: u64,
    wide: u64,
    scratch: u64,
}
const _: () = assert!(size_of::<RawQwenLongLexical>() == 168 && std::mem::offset_of!(RawQwenLongLexical, scratch) == 160);

impl QwenLongLexical {
    pub const NAME: &'static str = "state_qwen_long_lexical";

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

    /// So many bytes `gains` has; none if the numbers make no size.
    pub fn gains_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4)])
    }

    /// So many bytes `features` has; none if the numbers make no size.
    pub fn features_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[whole(rows), whole(16), whole(128)])
    }

    /// So many bytes `key` has; none if the numbers make no size.
    pub fn key_bytes() -> Option<u64> {
        bytes(16, &[whole(8192), whole(2048)])
    }

    /// So many bytes `value` has; none if the numbers make no size.
    pub fn value_bytes() -> Option<u64> {
        bytes(16, &[whole(2048), whole(2048)])
    }

    /// So many bytes `nk` has; none if the numbers make no size.
    pub fn nk_bytes() -> Option<u64> {
        bytes(16, &[whole(4), whole(2048)])
    }

    /// So many bytes `nq` has; none if the numbers make no size.
    pub fn nq_bytes() -> Option<u64> {
        bytes(16, &[whole(4), whole(2048)])
    }

    /// So many bytes `nc` has; none if the numbers make no size.
    pub fn nc_bytes() -> Option<u64> {
        bytes(16, &[whole(4), whole(2048)])
    }

    /// So many bytes `conv` has; none if the numbers make no size.
    pub fn conv_bytes() -> Option<u64> {
        bytes(16, &[whole(8192), whole(4)])
    }

    /// So many bytes `past` has; none if the numbers make no size.
    pub fn past_bytes() -> Option<u64> {
        bytes(16, &[whole(9), whole(8192)])
    }

    /// So many bytes `history` has; none if the numbers make no size.
    pub fn history_bytes(keep: i32) -> Option<u64> {
        bytes(16, &[whole(keep), whole(9), whole(8192)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(2048)])
    }

    /// So many bytes `scratch` has; none if the numbers make no size.
    pub fn scratch_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), plus(times(whole(8192), whole(3)), whole(2048))])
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
        range("rows", &[self.rows], 1024..=4096)?;
        range("start", &[self.start], 0..=0)?;
        self.gains.takes("gains", Self::gains_bytes(self.rows), 4)?;
        range("keep", &[self.keep], 1..=1)?;
        self.features.takes("features", Self::features_bytes(self.rows), 16)?;
        self.key.takes("key", Self::key_bytes(), 16)?;
        self.value.takes("value", Self::value_bytes(), 16)?;
        self.nk.takes("nk", Self::nk_bytes(), 16)?;
        self.nq.takes("nq", Self::nq_bytes(), 16)?;
        self.nc.takes("nc", Self::nc_bytes(), 16)?;
        self.conv.takes("conv", Self::conv_bytes(), 16)?;
        self.past.takes("past", Self::past_bytes(), 16)?;
        self.history.takes("history", Self::history_bytes(self.keep), 16)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 4)?;
        self.scratch.takes("scratch", Self::scratch_bytes(self.rows), 4)?;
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
            Some((Use::In, "gains", self.gains.first(Self::gains_bytes(self.rows)))),
            Some((Use::In, "features", self.features.first(Self::features_bytes(self.rows)))),
            Some((Use::In, "key", self.key.first(Self::key_bytes()))),
            Some((Use::In, "value", self.value.first(Self::value_bytes()))),
            Some((Use::In, "nk", self.nk.first(Self::nk_bytes()))),
            Some((Use::In, "nq", self.nq.first(Self::nq_bytes()))),
            Some((Use::In, "nc", self.nc.first(Self::nc_bytes()))),
            Some((Use::In, "conv", self.conv.first(Self::conv_bytes()))),
            Some((Use::In, "past", self.past.first(Self::past_bytes()))),
            Some((Use::Out, "history", self.history.first(Self::history_bytes(self.keep)))),
            Some((Use::InOut, "wide", self.wide.first(Self::wide_bytes(self.rows)))),
            Some((Use::Work, "scratch", self.scratch.first(Self::scratch_bytes(self.rows)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenLongLexical> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenLongLexical {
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
            start: self.start,
            gains: ground.address(self.gains)?,
            keep: self.keep,
            scale: self.scale,
            features: ground.address(self.features)?,
            key: ground.address(self.key)?,
            value: ground.address(self.value)?,
            nk: ground.address(self.nk)?,
            nq: ground.address(self.nq)?,
            nc: ground.address(self.nc)?,
            conv: ground.address(self.conv)?,
            past: ground.address(self.past)?,
            history: ground.address(self.history)?,
            wide: ground.address(self.wide)?,
            scratch: ground.address(self.scratch)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_long_lexical)(&raw, queue) }, of.why)
    }
}

/// Mix four residual streams with FP16 M8 weights
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct M8 {
    /// 1..=4096
    pub rows: i32,
    /// 0..=1
    pub inject: i32,
    /// read: f32 [rows][8192], at a multiple of 4
    pub wide: Spot,
    /// read: half [8192], at a multiple of 16
    pub norm: Spot,
    /// read: half [32 + inject][512][8][16], at a multiple of 16
    pub down: Spot,
    /// read: half [128][4][16][16][16], at a multiple of 16
    pub up: Spot,
    /// written: half [rows][2048], at a multiple of 16
    pub hidden: Spot,
    /// written: f32 [rows][4], at a multiple of 4
    pub gains: Spot,
    /// work space: f32 [rows][8448], at a multiple of 4
    pub scratch: Spot,
}

#[repr(C)]
pub(crate) struct RawM8 {
    rows: i32,
    inject: i32,
    wide: u64,
    norm: u64,
    down: u64,
    up: u64,
    hidden: u64,
    gains: u64,
    scratch: u64,
}
const _: () = assert!(size_of::<RawM8>() == 64 && std::mem::offset_of!(RawM8, scratch) == 56);

impl M8 {
    pub const NAME: &'static str = "state_m8";

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(8192)])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(16, &[whole(8192)])
    }

    /// So many bytes `down` has; none if the numbers make no size.
    pub fn down_bytes(inject: i32) -> Option<u64> {
        bytes(16, &[plus(whole(32), whole(inject)), whole(512), whole(8), whole(16)])
    }

    /// So many bytes `up` has; none if the numbers make no size.
    pub fn up_bytes() -> Option<u64> {
        bytes(16, &[whole(128), whole(4), whole(16), whole(16), whole(16)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `gains` has; none if the numbers make no size.
    pub fn gains_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4)])
    }

    /// So many bytes `scratch` has; none if the numbers make no size.
    pub fn scratch_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(8448)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4096)?;
        range("inject", &[self.inject], 0..=1)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 4)?;
        self.norm.takes("norm", Self::norm_bytes(), 16)?;
        self.down.takes("down", Self::down_bytes(self.inject), 16)?;
        self.up.takes("up", Self::up_bytes(), 16)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.gains.takes("gains", Self::gains_bytes(self.rows), 4)?;
        self.scratch.takes("scratch", Self::scratch_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "wide", self.wide.first(Self::wide_bytes(self.rows))),
            (Use::In, "norm", self.norm.first(Self::norm_bytes())),
            (Use::In, "down", self.down.first(Self::down_bytes(self.inject))),
            (Use::In, "up", self.up.first(Self::up_bytes())),
            (Use::Out, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
            (Use::Out, "gains", self.gains.first(Self::gains_bytes(self.rows))),
            (Use::Work, "scratch", self.scratch.first(Self::scratch_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawM8> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawM8 {
            rows: self.rows,
            inject: self.inject,
            wide: ground.address(self.wide)?,
            norm: ground.address(self.norm)?,
            down: ground.address(self.down)?,
            up: ground.address(self.up)?,
            hidden: ground.address(self.hidden)?,
            gains: ground.address(self.gains)?,
            scratch: ground.address(self.scratch)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.m8)(&raw, queue) }, of.why)
    }
}

/// Inject the last result and mix four residual streams with M8 weights
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AddM8 {
    /// 1..=4096
    pub rows: i32,
    /// 0..=1
    pub inject: i32,
    /// read: half [rows][2048], at a multiple of 16
    pub result: Spot,
    /// read and written: f32 [rows][8192], at a multiple of 4
    pub wide: Spot,
    /// read: half [8192], at a multiple of 16
    pub norm: Spot,
    /// read: half [32 + inject][512][8][16], at a multiple of 16
    pub down: Spot,
    /// read: half [128][4][16][16][16], at a multiple of 16
    pub up: Spot,
    /// written: half [rows][2048], at a multiple of 16
    pub hidden: Spot,
    /// read and written: f32 [rows][4], at a multiple of 4
    pub gains: Spot,
    /// work space: f32 [rows][8448], at a multiple of 4
    pub scratch: Spot,
}

#[repr(C)]
pub(crate) struct RawAddM8 {
    rows: i32,
    inject: i32,
    result: u64,
    wide: u64,
    norm: u64,
    down: u64,
    up: u64,
    hidden: u64,
    gains: u64,
    scratch: u64,
}
const _: () = assert!(size_of::<RawAddM8>() == 72 && std::mem::offset_of!(RawAddM8, scratch) == 64);

impl AddM8 {
    pub const NAME: &'static str = "state_add_m8";

    /// So many bytes `result` has; none if the numbers make no size.
    pub fn result_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(8192)])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(16, &[whole(8192)])
    }

    /// So many bytes `down` has; none if the numbers make no size.
    pub fn down_bytes(inject: i32) -> Option<u64> {
        bytes(16, &[plus(whole(32), whole(inject)), whole(512), whole(8), whole(16)])
    }

    /// So many bytes `up` has; none if the numbers make no size.
    pub fn up_bytes() -> Option<u64> {
        bytes(16, &[whole(128), whole(4), whole(16), whole(16), whole(16)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `gains` has; none if the numbers make no size.
    pub fn gains_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4)])
    }

    /// So many bytes `scratch` has; none if the numbers make no size.
    pub fn scratch_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(8448)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4096)?;
        range("inject", &[self.inject], 0..=1)?;
        self.result.takes("result", Self::result_bytes(self.rows), 16)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 4)?;
        self.norm.takes("norm", Self::norm_bytes(), 16)?;
        self.down.takes("down", Self::down_bytes(self.inject), 16)?;
        self.up.takes("up", Self::up_bytes(), 16)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.gains.takes("gains", Self::gains_bytes(self.rows), 4)?;
        self.scratch.takes("scratch", Self::scratch_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "result", self.result.first(Self::result_bytes(self.rows))),
            (Use::InOut, "wide", self.wide.first(Self::wide_bytes(self.rows))),
            (Use::In, "norm", self.norm.first(Self::norm_bytes())),
            (Use::In, "down", self.down.first(Self::down_bytes(self.inject))),
            (Use::In, "up", self.up.first(Self::up_bytes())),
            (Use::Out, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
            (Use::InOut, "gains", self.gains.first(Self::gains_bytes(self.rows))),
            (Use::Work, "scratch", self.scratch.first(Self::scratch_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawAddM8> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawAddM8 {
            rows: self.rows,
            inject: self.inject,
            result: ground.address(self.result)?,
            wide: ground.address(self.wide)?,
            norm: ground.address(self.norm)?,
            down: ground.address(self.down)?,
            up: ground.address(self.up)?,
            hidden: ground.address(self.hidden)?,
            gains: ground.address(self.gains)?,
            scratch: ground.address(self.scratch)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.add_m8)(&raw, queue) }, of.why)
    }
}

/// Take rank-ordered FP32 sums while loading the four-stream mixer
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenM8 {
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
    /// 0..=1
    pub inject: i32,
    /// read and written: f32 [rows][8192], at a multiple of 4
    pub wide: Spot,
    /// read: half [8192], at a multiple of 16
    pub norm: Spot,
    /// read: half [32 + inject][512][8][16], at a multiple of 16
    pub down: Spot,
    /// read: half [128][4][16][16][16], at a multiple of 16
    pub up: Spot,
    /// written: half [rows][2048], at a multiple of 16
    pub hidden: Spot,
    /// read and written: f32 [rows][4], at a multiple of 4
    pub gains: Spot,
    /// work space: f32 [rows][8448], at a multiple of 4
    pub scratch: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenM8 {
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
    inject: i32,
    wide: u64,
    norm: u64,
    down: u64,
    up: u64,
    hidden: u64,
    gains: u64,
    scratch: u64,
}
const _: () = assert!(size_of::<RawQwenM8>() == 120 && std::mem::offset_of!(RawQwenM8, scratch) == 112);

impl QwenM8 {
    pub const NAME: &'static str = "state_qwen_m8";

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

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(8192)])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(16, &[whole(8192)])
    }

    /// So many bytes `down` has; none if the numbers make no size.
    pub fn down_bytes(inject: i32) -> Option<u64> {
        bytes(16, &[plus(whole(32), whole(inject)), whole(512), whole(8), whole(16)])
    }

    /// So many bytes `up` has; none if the numbers make no size.
    pub fn up_bytes() -> Option<u64> {
        bytes(16, &[whole(128), whole(4), whole(16), whole(16), whole(16)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `gains` has; none if the numbers make no size.
    pub fn gains_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4)])
    }

    /// So many bytes `scratch` has; none if the numbers make no size.
    pub fn scratch_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(8448)])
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
        range("inject", &[self.inject], 0..=1)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 4)?;
        self.norm.takes("norm", Self::norm_bytes(), 16)?;
        self.down.takes("down", Self::down_bytes(self.inject), 16)?;
        self.up.takes("up", Self::up_bytes(), 16)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        self.gains.takes("gains", Self::gains_bytes(self.rows), 4)?;
        self.scratch.takes("scratch", Self::scratch_bytes(self.rows), 4)?;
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
            Some((Use::InOut, "wide", self.wide.first(Self::wide_bytes(self.rows)))),
            Some((Use::In, "norm", self.norm.first(Self::norm_bytes()))),
            Some((Use::In, "down", self.down.first(Self::down_bytes(self.inject)))),
            Some((Use::In, "up", self.up.first(Self::up_bytes()))),
            Some((Use::Out, "hidden", self.hidden.first(Self::hidden_bytes(self.rows)))),
            Some((Use::InOut, "gains", self.gains.first(Self::gains_bytes(self.rows)))),
            Some((Use::Work, "scratch", self.scratch.first(Self::scratch_bytes(self.rows)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenM8> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenM8 {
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
            inject: self.inject,
            wide: ground.address(self.wide)?,
            norm: ground.address(self.norm)?,
            down: ground.address(self.down)?,
            up: ground.address(self.up)?,
            hidden: ground.address(self.hidden)?,
            gains: ground.address(self.gains)?,
            scratch: ground.address(self.scratch)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_m8)(&raw, queue) }, of.why)
    }
}

/// Advance the state of a medium Qwen prompt turn in groups of four rows
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenTurnDelta {
    /// 0..=3
    pub rank: i32,
    /// 2..=4
    pub cards: i32,
    /// 512..=1023
    pub rows: i32,
    /// 1..=1
    pub keep: i32,
    /// read: half [rows][12352 / cards], at a multiple of 16
    pub projected: Spot,
    /// read: half [8192][4], at a multiple of 16
    pub conv: Spot,
    /// read: half [32 / cards], at a multiple of 16
    pub decay: Spot,
    /// read: half [32 / cards], at a multiple of 16
    pub bias: Spot,
    /// read: half [128], at a multiple of 16
    pub norm: Spot,
    /// read: half [3][8192 / cards], at a multiple of 16
    pub past: Spot,
    /// read: f32 [32 / cards][128][128], at a multiple of 4
    pub before: Spot,
    /// written: half [keep][3][8192 / cards], at a multiple of 16
    pub history: Spot,
    /// written: f32 [keep][32 / cards][128][128], at a multiple of 4
    pub matrices: Spot,
    /// written: half [rows][4096 / cards], at a multiple of 16
    pub output: Spot,
    /// work space: f32 [rows][8192 / cards], at a multiple of 16
    pub scratch: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenTurnDelta {
    rank: i32,
    cards: i32,
    rows: i32,
    keep: i32,
    projected: u64,
    conv: u64,
    decay: u64,
    bias: u64,
    norm: u64,
    past: u64,
    before: u64,
    history: u64,
    matrices: u64,
    output: u64,
    scratch: u64,
}
const _: () = assert!(size_of::<RawQwenTurnDelta>() == 104 && std::mem::offset_of!(RawQwenTurnDelta, scratch) == 96);

impl QwenTurnDelta {
    pub const NAME: &'static str = "state_qwen_turn_delta";

    /// So many bytes `projected` has; none if the numbers make no size.
    pub fn projected_bytes(rows: i32, cards: i32) -> Option<u64> {
        bytes(16, &[whole(rows), over(whole(12352), whole(cards))])
    }

    /// So many bytes `conv` has; none if the numbers make no size.
    pub fn conv_bytes() -> Option<u64> {
        bytes(16, &[whole(8192), whole(4)])
    }

    /// So many bytes `decay` has; none if the numbers make no size.
    pub fn decay_bytes(cards: i32) -> Option<u64> {
        bytes(16, &[over(whole(32), whole(cards))])
    }

    /// So many bytes `bias` has; none if the numbers make no size.
    pub fn bias_bytes(cards: i32) -> Option<u64> {
        bytes(16, &[over(whole(32), whole(cards))])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(16, &[whole(128)])
    }

    /// So many bytes `past` has; none if the numbers make no size.
    pub fn past_bytes(cards: i32) -> Option<u64> {
        bytes(16, &[whole(3), over(whole(8192), whole(cards))])
    }

    /// So many bytes `before` has; none if the numbers make no size.
    pub fn before_bytes(cards: i32) -> Option<u64> {
        bytes(32, &[over(whole(32), whole(cards)), whole(128), whole(128)])
    }

    /// So many bytes `history` has; none if the numbers make no size.
    pub fn history_bytes(keep: i32, cards: i32) -> Option<u64> {
        bytes(16, &[whole(keep), whole(3), over(whole(8192), whole(cards))])
    }

    /// So many bytes `matrices` has; none if the numbers make no size.
    pub fn matrices_bytes(keep: i32, cards: i32) -> Option<u64> {
        bytes(32, &[whole(keep), over(whole(32), whole(cards)), whole(128), whole(128)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32, cards: i32) -> Option<u64> {
        bytes(16, &[whole(rows), over(whole(4096), whole(cards))])
    }

    /// So many bytes `scratch` has; none if the numbers make no size.
    pub fn scratch_bytes(rows: i32, cards: i32) -> Option<u64> {
        bytes(32, &[whole(rows), over(whole(8192), whole(cards))])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 2..=4)?;
        range("rows", &[self.rows], 512..=1023)?;
        range("keep", &[self.keep], 1..=1)?;
        self.projected.takes("projected", Self::projected_bytes(self.rows, self.cards), 16)?;
        self.conv.takes("conv", Self::conv_bytes(), 16)?;
        self.decay.takes("decay", Self::decay_bytes(self.cards), 16)?;
        self.bias.takes("bias", Self::bias_bytes(self.cards), 16)?;
        self.norm.takes("norm", Self::norm_bytes(), 16)?;
        self.past.takes("past", Self::past_bytes(self.cards), 16)?;
        self.before.takes("before", Self::before_bytes(self.cards), 4)?;
        self.history.takes("history", Self::history_bytes(self.keep, self.cards), 16)?;
        self.matrices.takes("matrices", Self::matrices_bytes(self.keep, self.cards), 4)?;
        self.output.takes("output", Self::output_bytes(self.rows, self.cards), 16)?;
        self.scratch.takes("scratch", Self::scratch_bytes(self.rows, self.cards), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "projected", self.projected.first(Self::projected_bytes(self.rows, self.cards))),
            (Use::In, "conv", self.conv.first(Self::conv_bytes())),
            (Use::In, "decay", self.decay.first(Self::decay_bytes(self.cards))),
            (Use::In, "bias", self.bias.first(Self::bias_bytes(self.cards))),
            (Use::In, "norm", self.norm.first(Self::norm_bytes())),
            (Use::In, "past", self.past.first(Self::past_bytes(self.cards))),
            (Use::In, "before", self.before.first(Self::before_bytes(self.cards))),
            (Use::Out, "history", self.history.first(Self::history_bytes(self.keep, self.cards))),
            (Use::Out, "matrices", self.matrices.first(Self::matrices_bytes(self.keep, self.cards))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows, self.cards))),
            (Use::Work, "scratch", self.scratch.first(Self::scratch_bytes(self.rows, self.cards))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenTurnDelta> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenTurnDelta {
            rank: self.rank,
            cards: self.cards,
            rows: self.rows,
            keep: self.keep,
            projected: ground.address(self.projected)?,
            conv: ground.address(self.conv)?,
            decay: ground.address(self.decay)?,
            bias: ground.address(self.bias)?,
            norm: ground.address(self.norm)?,
            past: ground.address(self.past)?,
            before: ground.address(self.before)?,
            history: ground.address(self.history)?,
            matrices: ground.address(self.matrices)?,
            output: ground.address(self.output)?,
            scratch: ground.address(self.scratch)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_turn_delta)(&raw, queue) }, of.why)
    }
}

/// Project the owned part of a prompt turn and the nine lexical neighbours
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenTurnLexical {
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
    /// 512..=1023
    pub rows: i32,
    /// 0..=0
    pub start: i32,
    /// read: f32 [rows][4], at a multiple of 4
    pub gains: Spot,
    /// 1..=1
    pub keep: i32,
    /// 0.005126953125
    pub scale: f32,
    /// read: u8 [rows][16][128], at a multiple of 16. E4M3FN times scale, host lookup, bigrams then trigrams
    pub features: Spot,
    /// read: half [8192][2048], at a multiple of 16
    pub key: Spot,
    /// read: half [2048][2048], at a multiple of 16. one projection shared across streams
    pub value: Spot,
    /// read: half [4][2048], at a multiple of 16. d = dot(RMS(key*features,nk),RMS(wide,nq))/sqrt(2048) per stream
    pub nk: Spot,
    /// read: half [4][2048], at a multiple of 16
    pub nq: Spot,
    /// read: half [4][2048], at a multiple of 16. g = sigmoid(sign(d)*sqrt(max(abs(d),1e-6))) * value projection
    pub nc: Spot,
    /// read: half [8192][4], at a multiple of 16. taps -9,-6,-3,0 on RMS(g,nc)
    pub conv: Spot,
    /// read: half [9][8192], at a multiple of 16. oldest first, normalized values
    pub past: Spot,
    /// written: half [keep][9][8192], at a multiple of 16
    pub history: Spot,
    /// read and written: f32 [rows][4][2048], at a multiple of 4. add g + SiLU(depthwise conv)
    pub wide: Spot,
    /// work space: f32 [rows][(8192 * 3) + 2048], at a multiple of 4
    pub scratch: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenTurnLexical {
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
    start: i32,
    gains: u64,
    keep: i32,
    scale: f32,
    features: u64,
    key: u64,
    value: u64,
    nk: u64,
    nq: u64,
    nc: u64,
    conv: u64,
    past: u64,
    history: u64,
    wide: u64,
    scratch: u64,
}
const _: () = assert!(size_of::<RawQwenTurnLexical>() == 168 && std::mem::offset_of!(RawQwenTurnLexical, scratch) == 160);

impl QwenTurnLexical {
    pub const NAME: &'static str = "state_qwen_turn_lexical";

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

    /// So many bytes `gains` has; none if the numbers make no size.
    pub fn gains_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4)])
    }

    /// So many bytes `features` has; none if the numbers make no size.
    pub fn features_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[whole(rows), whole(16), whole(128)])
    }

    /// So many bytes `key` has; none if the numbers make no size.
    pub fn key_bytes() -> Option<u64> {
        bytes(16, &[whole(8192), whole(2048)])
    }

    /// So many bytes `value` has; none if the numbers make no size.
    pub fn value_bytes() -> Option<u64> {
        bytes(16, &[whole(2048), whole(2048)])
    }

    /// So many bytes `nk` has; none if the numbers make no size.
    pub fn nk_bytes() -> Option<u64> {
        bytes(16, &[whole(4), whole(2048)])
    }

    /// So many bytes `nq` has; none if the numbers make no size.
    pub fn nq_bytes() -> Option<u64> {
        bytes(16, &[whole(4), whole(2048)])
    }

    /// So many bytes `nc` has; none if the numbers make no size.
    pub fn nc_bytes() -> Option<u64> {
        bytes(16, &[whole(4), whole(2048)])
    }

    /// So many bytes `conv` has; none if the numbers make no size.
    pub fn conv_bytes() -> Option<u64> {
        bytes(16, &[whole(8192), whole(4)])
    }

    /// So many bytes `past` has; none if the numbers make no size.
    pub fn past_bytes() -> Option<u64> {
        bytes(16, &[whole(9), whole(8192)])
    }

    /// So many bytes `history` has; none if the numbers make no size.
    pub fn history_bytes(keep: i32) -> Option<u64> {
        bytes(16, &[whole(keep), whole(9), whole(8192)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(2048)])
    }

    /// So many bytes `scratch` has; none if the numbers make no size.
    pub fn scratch_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), plus(times(whole(8192), whole(3)), whole(2048))])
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
        range("rows", &[self.rows], 512..=1023)?;
        range("start", &[self.start], 0..=0)?;
        self.gains.takes("gains", Self::gains_bytes(self.rows), 4)?;
        range("keep", &[self.keep], 1..=1)?;
        self.features.takes("features", Self::features_bytes(self.rows), 16)?;
        self.key.takes("key", Self::key_bytes(), 16)?;
        self.value.takes("value", Self::value_bytes(), 16)?;
        self.nk.takes("nk", Self::nk_bytes(), 16)?;
        self.nq.takes("nq", Self::nq_bytes(), 16)?;
        self.nc.takes("nc", Self::nc_bytes(), 16)?;
        self.conv.takes("conv", Self::conv_bytes(), 16)?;
        self.past.takes("past", Self::past_bytes(), 16)?;
        self.history.takes("history", Self::history_bytes(self.keep), 16)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 4)?;
        self.scratch.takes("scratch", Self::scratch_bytes(self.rows), 4)?;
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
            Some((Use::In, "gains", self.gains.first(Self::gains_bytes(self.rows)))),
            Some((Use::In, "features", self.features.first(Self::features_bytes(self.rows)))),
            Some((Use::In, "key", self.key.first(Self::key_bytes()))),
            Some((Use::In, "value", self.value.first(Self::value_bytes()))),
            Some((Use::In, "nk", self.nk.first(Self::nk_bytes()))),
            Some((Use::In, "nq", self.nq.first(Self::nq_bytes()))),
            Some((Use::In, "nc", self.nc.first(Self::nc_bytes()))),
            Some((Use::In, "conv", self.conv.first(Self::conv_bytes()))),
            Some((Use::In, "past", self.past.first(Self::past_bytes()))),
            Some((Use::Out, "history", self.history.first(Self::history_bytes(self.keep)))),
            Some((Use::InOut, "wide", self.wide.first(Self::wide_bytes(self.rows)))),
            Some((Use::Work, "scratch", self.scratch.first(Self::scratch_bytes(self.rows)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenTurnLexical> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenTurnLexical {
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
            start: self.start,
            gains: ground.address(self.gains)?,
            keep: self.keep,
            scale: self.scale,
            features: ground.address(self.features)?,
            key: ground.address(self.key)?,
            value: ground.address(self.value)?,
            nk: ground.address(self.nk)?,
            nq: ground.address(self.nq)?,
            nc: ground.address(self.nc)?,
            conv: ground.address(self.conv)?,
            past: ground.address(self.past)?,
            history: ground.address(self.history)?,
            wide: ground.address(self.wide)?,
            scratch: ground.address(self.scratch)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_turn_lexical)(&raw, queue) }, of.why)
    }
}

/// Advance the state of a prompt on four cards, 32 rows at a time, on the tensor cores
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenBlockDelta {
    /// 0..=3
    pub rank: i32,
    /// 4..=4
    pub cards: i32,
    /// 256..=4096
    pub rows: i32,
    /// 1..=1
    pub keep: i32,
    /// read: half [rows][12352 / cards], at a multiple of 16
    pub projected: Spot,
    /// read: half [8192][4], at a multiple of 16
    pub conv: Spot,
    /// read: half [32 / cards], at a multiple of 16
    pub decay: Spot,
    /// read: half [32 / cards], at a multiple of 16
    pub bias: Spot,
    /// read: half [128], at a multiple of 16
    pub norm: Spot,
    /// read: half [3][8192 / cards], at a multiple of 16
    pub past: Spot,
    /// read: f32 [32 / cards][128][128], at a multiple of 4
    pub before: Spot,
    /// written: half [keep][3][8192 / cards], at a multiple of 16
    pub history: Spot,
    /// written: f32 [keep][32 / cards][128][128], at a multiple of 4
    pub matrices: Spot,
    /// written: half [rows][4096 / cards], at a multiple of 16
    pub output: Spot,
    /// work space: f32 [rows][8192 / cards], at a multiple of 16
    pub scratch: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenBlockDelta {
    rank: i32,
    cards: i32,
    rows: i32,
    keep: i32,
    projected: u64,
    conv: u64,
    decay: u64,
    bias: u64,
    norm: u64,
    past: u64,
    before: u64,
    history: u64,
    matrices: u64,
    output: u64,
    scratch: u64,
}
const _: () = assert!(size_of::<RawQwenBlockDelta>() == 104 && std::mem::offset_of!(RawQwenBlockDelta, scratch) == 96);

impl QwenBlockDelta {
    pub const NAME: &'static str = "state_qwen_block_delta";

    /// So many bytes `projected` has; none if the numbers make no size.
    pub fn projected_bytes(rows: i32, cards: i32) -> Option<u64> {
        bytes(16, &[whole(rows), over(whole(12352), whole(cards))])
    }

    /// So many bytes `conv` has; none if the numbers make no size.
    pub fn conv_bytes() -> Option<u64> {
        bytes(16, &[whole(8192), whole(4)])
    }

    /// So many bytes `decay` has; none if the numbers make no size.
    pub fn decay_bytes(cards: i32) -> Option<u64> {
        bytes(16, &[over(whole(32), whole(cards))])
    }

    /// So many bytes `bias` has; none if the numbers make no size.
    pub fn bias_bytes(cards: i32) -> Option<u64> {
        bytes(16, &[over(whole(32), whole(cards))])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(16, &[whole(128)])
    }

    /// So many bytes `past` has; none if the numbers make no size.
    pub fn past_bytes(cards: i32) -> Option<u64> {
        bytes(16, &[whole(3), over(whole(8192), whole(cards))])
    }

    /// So many bytes `before` has; none if the numbers make no size.
    pub fn before_bytes(cards: i32) -> Option<u64> {
        bytes(32, &[over(whole(32), whole(cards)), whole(128), whole(128)])
    }

    /// So many bytes `history` has; none if the numbers make no size.
    pub fn history_bytes(keep: i32, cards: i32) -> Option<u64> {
        bytes(16, &[whole(keep), whole(3), over(whole(8192), whole(cards))])
    }

    /// So many bytes `matrices` has; none if the numbers make no size.
    pub fn matrices_bytes(keep: i32, cards: i32) -> Option<u64> {
        bytes(32, &[whole(keep), over(whole(32), whole(cards)), whole(128), whole(128)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32, cards: i32) -> Option<u64> {
        bytes(16, &[whole(rows), over(whole(4096), whole(cards))])
    }

    /// So many bytes `scratch` has; none if the numbers make no size.
    pub fn scratch_bytes(rows: i32, cards: i32) -> Option<u64> {
        bytes(32, &[whole(rows), over(whole(8192), whole(cards))])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 4..=4)?;
        range("rows", &[self.rows], 256..=4096)?;
        range("keep", &[self.keep], 1..=1)?;
        self.projected.takes("projected", Self::projected_bytes(self.rows, self.cards), 16)?;
        self.conv.takes("conv", Self::conv_bytes(), 16)?;
        self.decay.takes("decay", Self::decay_bytes(self.cards), 16)?;
        self.bias.takes("bias", Self::bias_bytes(self.cards), 16)?;
        self.norm.takes("norm", Self::norm_bytes(), 16)?;
        self.past.takes("past", Self::past_bytes(self.cards), 16)?;
        self.before.takes("before", Self::before_bytes(self.cards), 4)?;
        self.history.takes("history", Self::history_bytes(self.keep, self.cards), 16)?;
        self.matrices.takes("matrices", Self::matrices_bytes(self.keep, self.cards), 4)?;
        self.output.takes("output", Self::output_bytes(self.rows, self.cards), 16)?;
        self.scratch.takes("scratch", Self::scratch_bytes(self.rows, self.cards), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "projected", self.projected.first(Self::projected_bytes(self.rows, self.cards))),
            (Use::In, "conv", self.conv.first(Self::conv_bytes())),
            (Use::In, "decay", self.decay.first(Self::decay_bytes(self.cards))),
            (Use::In, "bias", self.bias.first(Self::bias_bytes(self.cards))),
            (Use::In, "norm", self.norm.first(Self::norm_bytes())),
            (Use::In, "past", self.past.first(Self::past_bytes(self.cards))),
            (Use::In, "before", self.before.first(Self::before_bytes(self.cards))),
            (Use::Out, "history", self.history.first(Self::history_bytes(self.keep, self.cards))),
            (Use::Out, "matrices", self.matrices.first(Self::matrices_bytes(self.keep, self.cards))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows, self.cards))),
            (Use::Work, "scratch", self.scratch.first(Self::scratch_bytes(self.rows, self.cards))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenBlockDelta> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenBlockDelta {
            rank: self.rank,
            cards: self.cards,
            rows: self.rows,
            keep: self.keep,
            projected: ground.address(self.projected)?,
            conv: ground.address(self.conv)?,
            decay: ground.address(self.decay)?,
            bias: ground.address(self.bias)?,
            norm: ground.address(self.norm)?,
            past: ground.address(self.past)?,
            before: ground.address(self.before)?,
            history: ground.address(self.history)?,
            matrices: ground.address(self.matrices)?,
            output: ground.address(self.output)?,
            scratch: ground.address(self.scratch)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_block_delta)(&raw, queue) }, of.why)
    }
}

/// Advance the state of a prompt on one card, 32 rows at a time, on the tensor cores
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenBlockDeltaOne {
    /// 9..=4096
    pub rows: i32,
    /// 1..=1
    pub keep: i32,
    /// read: half [rows][12352], at a multiple of 16
    pub projected: Spot,
    /// read: half [8192][4], at a multiple of 16
    pub conv: Spot,
    /// read: half [32], at a multiple of 16
    pub decay: Spot,
    /// read: half [32], at a multiple of 16
    pub bias: Spot,
    /// read: half [128], at a multiple of 16
    pub norm: Spot,
    /// read: half [3][8192], at a multiple of 16
    pub past: Spot,
    /// read: f32 [32][128][128], at a multiple of 4
    pub before: Spot,
    /// written: half [keep][3][8192], at a multiple of 16
    pub history: Spot,
    /// written: f32 [keep][32][128][128], at a multiple of 4
    pub matrices: Spot,
    /// written: half [rows][4096], at a multiple of 16
    pub output: Spot,
    /// work space: f32 [up(rows, 32) / 32][231936], at a multiple of 16
    pub scratch: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenBlockDeltaOne {
    rows: i32,
    keep: i32,
    projected: u64,
    conv: u64,
    decay: u64,
    bias: u64,
    norm: u64,
    past: u64,
    before: u64,
    history: u64,
    matrices: u64,
    output: u64,
    scratch: u64,
}
const _: () = assert!(size_of::<RawQwenBlockDeltaOne>() == 96 && std::mem::offset_of!(RawQwenBlockDeltaOne, scratch) == 88);

impl QwenBlockDeltaOne {
    pub const NAME: &'static str = "state_qwen_block_delta_one";

    /// So many bytes `projected` has; none if the numbers make no size.
    pub fn projected_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(12352)])
    }

    /// So many bytes `conv` has; none if the numbers make no size.
    pub fn conv_bytes() -> Option<u64> {
        bytes(16, &[whole(8192), whole(4)])
    }

    /// So many bytes `decay` has; none if the numbers make no size.
    pub fn decay_bytes() -> Option<u64> {
        bytes(16, &[whole(32)])
    }

    /// So many bytes `bias` has; none if the numbers make no size.
    pub fn bias_bytes() -> Option<u64> {
        bytes(16, &[whole(32)])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(16, &[whole(128)])
    }

    /// So many bytes `past` has; none if the numbers make no size.
    pub fn past_bytes() -> Option<u64> {
        bytes(16, &[whole(3), whole(8192)])
    }

    /// So many bytes `before` has; none if the numbers make no size.
    pub fn before_bytes() -> Option<u64> {
        bytes(32, &[whole(32), whole(128), whole(128)])
    }

    /// So many bytes `history` has; none if the numbers make no size.
    pub fn history_bytes(keep: i32) -> Option<u64> {
        bytes(16, &[whole(keep), whole(3), whole(8192)])
    }

    /// So many bytes `matrices` has; none if the numbers make no size.
    pub fn matrices_bytes(keep: i32) -> Option<u64> {
        bytes(32, &[whole(keep), whole(32), whole(128), whole(128)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(4096)])
    }

    /// So many bytes `scratch` has; none if the numbers make no size.
    pub fn scratch_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[over(up(whole(rows), whole(32)), whole(32)), whole(231936)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 9..=4096)?;
        range("keep", &[self.keep], 1..=1)?;
        self.projected.takes("projected", Self::projected_bytes(self.rows), 16)?;
        self.conv.takes("conv", Self::conv_bytes(), 16)?;
        self.decay.takes("decay", Self::decay_bytes(), 16)?;
        self.bias.takes("bias", Self::bias_bytes(), 16)?;
        self.norm.takes("norm", Self::norm_bytes(), 16)?;
        self.past.takes("past", Self::past_bytes(), 16)?;
        self.before.takes("before", Self::before_bytes(), 4)?;
        self.history.takes("history", Self::history_bytes(self.keep), 16)?;
        self.matrices.takes("matrices", Self::matrices_bytes(self.keep), 4)?;
        self.output.takes("output", Self::output_bytes(self.rows), 16)?;
        self.scratch.takes("scratch", Self::scratch_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "projected", self.projected.first(Self::projected_bytes(self.rows))),
            (Use::In, "conv", self.conv.first(Self::conv_bytes())),
            (Use::In, "decay", self.decay.first(Self::decay_bytes())),
            (Use::In, "bias", self.bias.first(Self::bias_bytes())),
            (Use::In, "norm", self.norm.first(Self::norm_bytes())),
            (Use::In, "past", self.past.first(Self::past_bytes())),
            (Use::In, "before", self.before.first(Self::before_bytes())),
            (Use::Out, "history", self.history.first(Self::history_bytes(self.keep))),
            (Use::Out, "matrices", self.matrices.first(Self::matrices_bytes(self.keep))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
            (Use::Work, "scratch", self.scratch.first(Self::scratch_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenBlockDeltaOne> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenBlockDeltaOne {
            rows: self.rows,
            keep: self.keep,
            projected: ground.address(self.projected)?,
            conv: ground.address(self.conv)?,
            decay: ground.address(self.decay)?,
            bias: ground.address(self.bias)?,
            norm: ground.address(self.norm)?,
            past: ground.address(self.past)?,
            before: ground.address(self.before)?,
            history: ground.address(self.history)?,
            matrices: ground.address(self.matrices)?,
            output: ground.address(self.output)?,
            scratch: ground.address(self.scratch)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_block_delta_one)(&raw, queue) }, of.why)
    }
}

/// The same, but what the heads make of a row goes to the card that keeps the row's streams, beside what the three others put there
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenBlockInner {
    /// 0..=3
    pub rank: i32,
    /// 4..=4
    pub cards: i32,
    /// 256..=4096
    pub rows: i32,
    /// 64..=1024
    pub stripe: i32,
    /// 1..=1
    pub keep: i32,
    /// read: half [rows][12352 / cards], at a multiple of 16
    pub projected: Spot,
    /// read: half [8192][4], at a multiple of 16
    pub conv: Spot,
    /// read: half [32 / cards], at a multiple of 16
    pub decay: Spot,
    /// read: half [32 / cards], at a multiple of 16
    pub bias: Spot,
    /// read: half [128], at a multiple of 16
    pub norm: Spot,
    /// read: half [3][8192 / cards], at a multiple of 16
    pub past: Spot,
    /// read: f32 [32 / cards][128][128], at a multiple of 4
    pub before: Spot,
    /// written: half [keep][3][8192 / cards], at a multiple of 16
    pub history: Spot,
    /// written: f32 [keep][32 / cards][128][128], at a multiple of 4
    pub matrices: Spot,
    /// read and written: half [stripe][4096], at a multiple of 16
    pub inner0: Spot,
    /// read and written: half [stripe][4096], at a multiple of 16
    pub inner1: Spot,
    /// read and written: half [stripe][4096], at a multiple of 16
    pub inner2: Spot,
    /// read and written: half [stripe][4096], at a multiple of 16
    pub inner3: Spot,
    /// work space: f32 [rows][8192 / cards], at a multiple of 16
    pub scratch: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenBlockInner {
    rank: i32,
    cards: i32,
    rows: i32,
    stripe: i32,
    keep: i32,
    projected: u64,
    conv: u64,
    decay: u64,
    bias: u64,
    norm: u64,
    past: u64,
    before: u64,
    history: u64,
    matrices: u64,
    inner0: u64,
    inner1: u64,
    inner2: u64,
    inner3: u64,
    scratch: u64,
}
const _: () = assert!(size_of::<RawQwenBlockInner>() == 136 && std::mem::offset_of!(RawQwenBlockInner, scratch) == 128);

impl QwenBlockInner {
    pub const NAME: &'static str = "state_qwen_block_inner";

    /// So many bytes `projected` has; none if the numbers make no size.
    pub fn projected_bytes(rows: i32, cards: i32) -> Option<u64> {
        bytes(16, &[whole(rows), over(whole(12352), whole(cards))])
    }

    /// So many bytes `conv` has; none if the numbers make no size.
    pub fn conv_bytes() -> Option<u64> {
        bytes(16, &[whole(8192), whole(4)])
    }

    /// So many bytes `decay` has; none if the numbers make no size.
    pub fn decay_bytes(cards: i32) -> Option<u64> {
        bytes(16, &[over(whole(32), whole(cards))])
    }

    /// So many bytes `bias` has; none if the numbers make no size.
    pub fn bias_bytes(cards: i32) -> Option<u64> {
        bytes(16, &[over(whole(32), whole(cards))])
    }

    /// So many bytes `norm` has; none if the numbers make no size.
    pub fn norm_bytes() -> Option<u64> {
        bytes(16, &[whole(128)])
    }

    /// So many bytes `past` has; none if the numbers make no size.
    pub fn past_bytes(cards: i32) -> Option<u64> {
        bytes(16, &[whole(3), over(whole(8192), whole(cards))])
    }

    /// So many bytes `before` has; none if the numbers make no size.
    pub fn before_bytes(cards: i32) -> Option<u64> {
        bytes(32, &[over(whole(32), whole(cards)), whole(128), whole(128)])
    }

    /// So many bytes `history` has; none if the numbers make no size.
    pub fn history_bytes(keep: i32, cards: i32) -> Option<u64> {
        bytes(16, &[whole(keep), whole(3), over(whole(8192), whole(cards))])
    }

    /// So many bytes `matrices` has; none if the numbers make no size.
    pub fn matrices_bytes(keep: i32, cards: i32) -> Option<u64> {
        bytes(32, &[whole(keep), over(whole(32), whole(cards)), whole(128), whole(128)])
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

    /// So many bytes `scratch` has; none if the numbers make no size.
    pub fn scratch_bytes(rows: i32, cards: i32) -> Option<u64> {
        bytes(32, &[whole(rows), over(whole(8192), whole(cards))])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 4..=4)?;
        range("rows", &[self.rows], 256..=4096)?;
        range("stripe", &[self.stripe], 64..=1024)?;
        range("keep", &[self.keep], 1..=1)?;
        self.projected.takes("projected", Self::projected_bytes(self.rows, self.cards), 16)?;
        self.conv.takes("conv", Self::conv_bytes(), 16)?;
        self.decay.takes("decay", Self::decay_bytes(self.cards), 16)?;
        self.bias.takes("bias", Self::bias_bytes(self.cards), 16)?;
        self.norm.takes("norm", Self::norm_bytes(), 16)?;
        self.past.takes("past", Self::past_bytes(self.cards), 16)?;
        self.before.takes("before", Self::before_bytes(self.cards), 4)?;
        self.history.takes("history", Self::history_bytes(self.keep, self.cards), 16)?;
        self.matrices.takes("matrices", Self::matrices_bytes(self.keep, self.cards), 4)?;
        self.inner0.takes("inner0", Self::inner0_bytes(self.stripe), 16)?;
        self.inner1.takes("inner1", Self::inner1_bytes(self.stripe), 16)?;
        self.inner2.takes("inner2", Self::inner2_bytes(self.stripe), 16)?;
        self.inner3.takes("inner3", Self::inner3_bytes(self.stripe), 16)?;
        self.scratch.takes("scratch", Self::scratch_bytes(self.rows, self.cards), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "projected", self.projected.first(Self::projected_bytes(self.rows, self.cards))),
            (Use::In, "conv", self.conv.first(Self::conv_bytes())),
            (Use::In, "decay", self.decay.first(Self::decay_bytes(self.cards))),
            (Use::In, "bias", self.bias.first(Self::bias_bytes(self.cards))),
            (Use::In, "norm", self.norm.first(Self::norm_bytes())),
            (Use::In, "past", self.past.first(Self::past_bytes(self.cards))),
            (Use::In, "before", self.before.first(Self::before_bytes(self.cards))),
            (Use::Out, "history", self.history.first(Self::history_bytes(self.keep, self.cards))),
            (Use::Out, "matrices", self.matrices.first(Self::matrices_bytes(self.keep, self.cards))),
            (Use::InOut, "inner0", self.inner0.first(Self::inner0_bytes(self.stripe))),
            (Use::InOut, "inner1", self.inner1.first(Self::inner1_bytes(self.stripe))),
            (Use::InOut, "inner2", self.inner2.first(Self::inner2_bytes(self.stripe))),
            (Use::InOut, "inner3", self.inner3.first(Self::inner3_bytes(self.stripe))),
            (Use::Work, "scratch", self.scratch.first(Self::scratch_bytes(self.rows, self.cards))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenBlockInner> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenBlockInner {
            rank: self.rank,
            cards: self.cards,
            rows: self.rows,
            stripe: self.stripe,
            keep: self.keep,
            projected: ground.address(self.projected)?,
            conv: ground.address(self.conv)?,
            decay: ground.address(self.decay)?,
            bias: ground.address(self.bias)?,
            norm: ground.address(self.norm)?,
            past: ground.address(self.past)?,
            before: ground.address(self.before)?,
            history: ground.address(self.history)?,
            matrices: ground.address(self.matrices)?,
            inner0: ground.address(self.inner0)?,
            inner1: ground.address(self.inner1)?,
            inner2: ground.address(self.inner2)?,
            inner3: ground.address(self.inner3)?,
            scratch: ground.address(self.scratch)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_block_inner)(&raw, queue) }, of.why)
    }
}

/// Put a local mixer's rows in the full hidden matrix of all four cards
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenGather {
    /// 0..=3
    pub rank: i32,
    /// 17..=4096
    pub rows: i32,
    /// 5..=1024
    pub stripe: i32,
    /// 2..=1024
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
    /// read: half [owned][2048], at a multiple of 16
    pub local: Spot,
    /// written: half [rows][2048], at a multiple of 16
    pub hidden: Spot,
    /// written: half [owned][2048], at a multiple of 16
    pub peer0: Spot,
    /// written: half [owned][2048], at a multiple of 16
    pub peer1: Spot,
    /// written: half [owned][2048], at a multiple of 16
    pub peer2: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenGather {
    rank: i32,
    rows: i32,
    stripe: i32,
    owned: i32,
    state: u64,
    mail0: u64,
    mail1: u64,
    mail2: u64,
    mail3: u64,
    local: u64,
    hidden: u64,
    peer0: u64,
    peer1: u64,
    peer2: u64,
}
const _: () = assert!(size_of::<RawQwenGather>() == 96 && std::mem::offset_of!(RawQwenGather, peer2) == 88);

impl QwenGather {
    pub const NAME: &'static str = "state_qwen_gather";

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

    /// So many bytes `local` has; none if the numbers make no size.
    pub fn local_bytes(owned: i32) -> Option<u64> {
        bytes(16, &[whole(owned), whole(2048)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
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
        range("rows", &[self.rows], 17..=4096)?;
        range("stripe", &[self.stripe], 5..=1024)?;
        range("owned", &[self.owned], 2..=1024)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.mail0.takes("mail0", Self::mail0_bytes(), 16)?;
        self.mail1.takes("mail1", Self::mail1_bytes(), 16)?;
        self.mail2.takes("mail2", Self::mail2_bytes(), 16)?;
        self.mail3.takes("mail3", Self::mail3_bytes(), 16)?;
        self.local.takes("local", Self::local_bytes(self.owned), 16)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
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
            (Use::In, "local", self.local.first(Self::local_bytes(self.owned))),
            (Use::Out, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
            (Use::Out, "peer0", self.peer0.first(Self::peer0_bytes(self.owned))),
            (Use::Out, "peer1", self.peer1.first(Self::peer1_bytes(self.owned))),
            (Use::Out, "peer2", self.peer2.first(Self::peer2_bytes(self.owned))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenGather> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenGather {
            rank: self.rank,
            rows: self.rows,
            stripe: self.stripe,
            owned: self.owned,
            state: ground.address(self.state)?,
            mail0: ground.address(self.mail0)?,
            mail1: ground.address(self.mail1)?,
            mail2: ground.address(self.mail2)?,
            mail3: ground.address(self.mail3)?,
            local: ground.address(self.local)?,
            hidden: ground.address(self.hidden)?,
            peer0: ground.address(self.peer0)?,
            peer1: ground.address(self.peer1)?,
            peer2: ground.address(self.peer2)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_gather)(&raw, queue) }, of.why)
    }
}

/// Add the first experts and project the local rows, leaving normalized halves in place of the shares
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenNgram {
    /// 0..=3
    pub rank: i32,
    /// 17..=4096
    pub rows: i32,
    /// 5..=1024
    pub stripe: i32,
    /// 2..=1024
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
    /// read and written: half [4][stripe][2048], at a multiple of 16
    pub share: Spot,
    /// read: f32 [owned][4], at a multiple of 16
    pub gains: Spot,
    pub scale: f32,
    /// read: u8 [owned][2048], at a multiple of 16
    pub features: Spot,
    /// read: half [8192][2048], at a multiple of 16
    pub key: Spot,
    /// read: half [2048][2048], at a multiple of 16
    pub value: Spot,
    /// read: half [4][2048], at a multiple of 16
    pub nk: Spot,
    /// read: half [4][2048], at a multiple of 16
    pub nq: Spot,
    /// read: half [4][2048], at a multiple of 16
    pub nc: Spot,
    /// read and written: f32 [owned][4][2048], at a multiple of 16
    pub wide: Spot,
    /// written: f32 [owned][4][2048], at a multiple of 16
    pub gated: Spot,
    /// work space: f32 [owned][12288], at a multiple of 16
    pub scratch: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenNgram {
    rank: i32,
    rows: i32,
    stripe: i32,
    owned: i32,
    state: u64,
    mail0: u64,
    mail1: u64,
    mail2: u64,
    mail3: u64,
    share: u64,
    gains: u64,
    scale: f32,
    features: u64,
    key: u64,
    value: u64,
    nk: u64,
    nq: u64,
    nc: u64,
    wide: u64,
    gated: u64,
    scratch: u64,
}
const _: () = assert!(size_of::<RawQwenNgram>() == 152 && std::mem::offset_of!(RawQwenNgram, scratch) == 144);

impl QwenNgram {
    pub const NAME: &'static str = "state_qwen_ngram";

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
    pub fn share_bytes(stripe: i32) -> Option<u64> {
        bytes(16, &[whole(4), whole(stripe), whole(2048)])
    }

    /// So many bytes `gains` has; none if the numbers make no size.
    pub fn gains_bytes(owned: i32) -> Option<u64> {
        bytes(32, &[whole(owned), whole(4)])
    }

    /// So many bytes `features` has; none if the numbers make no size.
    pub fn features_bytes(owned: i32) -> Option<u64> {
        bytes(8, &[whole(owned), whole(2048)])
    }

    /// So many bytes `key` has; none if the numbers make no size.
    pub fn key_bytes() -> Option<u64> {
        bytes(16, &[whole(8192), whole(2048)])
    }

    /// So many bytes `value` has; none if the numbers make no size.
    pub fn value_bytes() -> Option<u64> {
        bytes(16, &[whole(2048), whole(2048)])
    }

    /// So many bytes `nk` has; none if the numbers make no size.
    pub fn nk_bytes() -> Option<u64> {
        bytes(16, &[whole(4), whole(2048)])
    }

    /// So many bytes `nq` has; none if the numbers make no size.
    pub fn nq_bytes() -> Option<u64> {
        bytes(16, &[whole(4), whole(2048)])
    }

    /// So many bytes `nc` has; none if the numbers make no size.
    pub fn nc_bytes() -> Option<u64> {
        bytes(16, &[whole(4), whole(2048)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(owned: i32) -> Option<u64> {
        bytes(32, &[whole(owned), whole(4), whole(2048)])
    }

    /// So many bytes `gated` has; none if the numbers make no size.
    pub fn gated_bytes(owned: i32) -> Option<u64> {
        bytes(32, &[whole(owned), whole(4), whole(2048)])
    }

    /// So many bytes `scratch` has; none if the numbers make no size.
    pub fn scratch_bytes(owned: i32) -> Option<u64> {
        bytes(32, &[whole(owned), whole(12288)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("rows", &[self.rows], 17..=4096)?;
        range("stripe", &[self.stripe], 5..=1024)?;
        range("owned", &[self.owned], 2..=1024)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.mail0.takes("mail0", Self::mail0_bytes(), 16)?;
        self.mail1.takes("mail1", Self::mail1_bytes(), 16)?;
        self.mail2.takes("mail2", Self::mail2_bytes(), 16)?;
        self.mail3.takes("mail3", Self::mail3_bytes(), 16)?;
        self.share.takes("share", Self::share_bytes(self.stripe), 16)?;
        self.gains.takes("gains", Self::gains_bytes(self.owned), 16)?;
        self.features.takes("features", Self::features_bytes(self.owned), 16)?;
        self.key.takes("key", Self::key_bytes(), 16)?;
        self.value.takes("value", Self::value_bytes(), 16)?;
        self.nk.takes("nk", Self::nk_bytes(), 16)?;
        self.nq.takes("nq", Self::nq_bytes(), 16)?;
        self.nc.takes("nc", Self::nc_bytes(), 16)?;
        self.wide.takes("wide", Self::wide_bytes(self.owned), 16)?;
        self.gated.takes("gated", Self::gated_bytes(self.owned), 16)?;
        self.scratch.takes("scratch", Self::scratch_bytes(self.owned), 16)?;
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
            (Use::InOut, "share", self.share.first(Self::share_bytes(self.stripe))),
            (Use::In, "gains", self.gains.first(Self::gains_bytes(self.owned))),
            (Use::In, "features", self.features.first(Self::features_bytes(self.owned))),
            (Use::In, "key", self.key.first(Self::key_bytes())),
            (Use::In, "value", self.value.first(Self::value_bytes())),
            (Use::In, "nk", self.nk.first(Self::nk_bytes())),
            (Use::In, "nq", self.nq.first(Self::nq_bytes())),
            (Use::In, "nc", self.nc.first(Self::nc_bytes())),
            (Use::InOut, "wide", self.wide.first(Self::wide_bytes(self.owned))),
            (Use::Out, "gated", self.gated.first(Self::gated_bytes(self.owned))),
            (Use::Work, "scratch", self.scratch.first(Self::scratch_bytes(self.owned))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenNgram> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenNgram {
            rank: self.rank,
            rows: self.rows,
            stripe: self.stripe,
            owned: self.owned,
            state: ground.address(self.state)?,
            mail0: ground.address(self.mail0)?,
            mail1: ground.address(self.mail1)?,
            mail2: ground.address(self.mail2)?,
            mail3: ground.address(self.mail3)?,
            share: ground.address(self.share)?,
            gains: ground.address(self.gains)?,
            scale: self.scale,
            features: ground.address(self.features)?,
            key: ground.address(self.key)?,
            value: ground.address(self.value)?,
            nk: ground.address(self.nk)?,
            nq: ground.address(self.nq)?,
            nc: ground.address(self.nc)?,
            wide: ground.address(self.wide)?,
            gated: ground.address(self.gated)?,
            scratch: ground.address(self.scratch)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_ngram)(&raw, queue) }, of.why)
    }
}

/// Convolve this chat's local rows and keep its last nine normalized rows on each card
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenConvolve {
    /// 0..=3
    pub rank: i32,
    /// 17..=4096
    pub rows: i32,
    /// 5..=1024
    pub stripe: i32,
    /// 2..=1024
    pub owned: i32,
    /// read: u8 [256], at a multiple of 16
    pub state: Spot,
    /// 0..=4095
    pub start: i32,
    /// 1..=4096
    pub count: i32,
    /// 1..=8
    pub keep: i32,
    /// read: half [stripe][8192], at a multiple of 16
    pub share0: Spot,
    /// read: half [stripe][8192], at a multiple of 16
    pub share1: Spot,
    /// read: half [stripe][8192], at a multiple of 16
    pub share2: Spot,
    /// read: half [stripe][8192], at a multiple of 16
    pub share3: Spot,
    /// read: half [8192][4], at a multiple of 16
    pub conv: Spot,
    /// read: half [9][8192], at a multiple of 16
    pub past: Spot,
    /// written: half [keep][9][8192], at a multiple of 16
    pub history: Spot,
    /// read: f32 [owned][8192], at a multiple of 16
    pub gated: Spot,
    /// read and written: f32 [owned][8192], at a multiple of 16
    pub wide: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenConvolve {
    rank: i32,
    rows: i32,
    stripe: i32,
    owned: i32,
    state: u64,
    start: i32,
    count: i32,
    keep: i32,
    share0: u64,
    share1: u64,
    share2: u64,
    share3: u64,
    conv: u64,
    past: u64,
    history: u64,
    gated: u64,
    wide: u64,
}
const _: () = assert!(size_of::<RawQwenConvolve>() == 112 && std::mem::offset_of!(RawQwenConvolve, wide) == 104);

impl QwenConvolve {
    pub const NAME: &'static str = "state_qwen_convolve";

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `share0` has; none if the numbers make no size.
    pub fn share0_bytes(stripe: i32) -> Option<u64> {
        bytes(16, &[whole(stripe), whole(8192)])
    }

    /// So many bytes `share1` has; none if the numbers make no size.
    pub fn share1_bytes(stripe: i32) -> Option<u64> {
        bytes(16, &[whole(stripe), whole(8192)])
    }

    /// So many bytes `share2` has; none if the numbers make no size.
    pub fn share2_bytes(stripe: i32) -> Option<u64> {
        bytes(16, &[whole(stripe), whole(8192)])
    }

    /// So many bytes `share3` has; none if the numbers make no size.
    pub fn share3_bytes(stripe: i32) -> Option<u64> {
        bytes(16, &[whole(stripe), whole(8192)])
    }

    /// So many bytes `conv` has; none if the numbers make no size.
    pub fn conv_bytes() -> Option<u64> {
        bytes(16, &[whole(8192), whole(4)])
    }

    /// So many bytes `past` has; none if the numbers make no size.
    pub fn past_bytes() -> Option<u64> {
        bytes(16, &[whole(9), whole(8192)])
    }

    /// So many bytes `history` has; none if the numbers make no size.
    pub fn history_bytes(keep: i32) -> Option<u64> {
        bytes(16, &[whole(keep), whole(9), whole(8192)])
    }

    /// So many bytes `gated` has; none if the numbers make no size.
    pub fn gated_bytes(owned: i32) -> Option<u64> {
        bytes(32, &[whole(owned), whole(8192)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(owned: i32) -> Option<u64> {
        bytes(32, &[whole(owned), whole(8192)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("rows", &[self.rows], 17..=4096)?;
        range("stripe", &[self.stripe], 5..=1024)?;
        range("owned", &[self.owned], 2..=1024)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        range("start", &[self.start], 0..=4095)?;
        range("count", &[self.count], 1..=4096)?;
        range("keep", &[self.keep], 1..=8)?;
        self.share0.takes("share0", Self::share0_bytes(self.stripe), 16)?;
        self.share1.takes("share1", Self::share1_bytes(self.stripe), 16)?;
        self.share2.takes("share2", Self::share2_bytes(self.stripe), 16)?;
        self.share3.takes("share3", Self::share3_bytes(self.stripe), 16)?;
        self.conv.takes("conv", Self::conv_bytes(), 16)?;
        self.past.takes("past", Self::past_bytes(), 16)?;
        self.history.takes("history", Self::history_bytes(self.keep), 16)?;
        self.gated.takes("gated", Self::gated_bytes(self.owned), 16)?;
        self.wide.takes("wide", Self::wide_bytes(self.owned), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "state", self.state.first(Self::state_bytes())),
            (Use::In, "share0", self.share0.first(Self::share0_bytes(self.stripe))),
            (Use::In, "share1", self.share1.first(Self::share1_bytes(self.stripe))),
            (Use::In, "share2", self.share2.first(Self::share2_bytes(self.stripe))),
            (Use::In, "share3", self.share3.first(Self::share3_bytes(self.stripe))),
            (Use::In, "conv", self.conv.first(Self::conv_bytes())),
            (Use::In, "past", self.past.first(Self::past_bytes())),
            (Use::Out, "history", self.history.first(Self::history_bytes(self.keep))),
            (Use::In, "gated", self.gated.first(Self::gated_bytes(self.owned))),
            (Use::InOut, "wide", self.wide.first(Self::wide_bytes(self.owned))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenConvolve> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenConvolve {
            rank: self.rank,
            rows: self.rows,
            stripe: self.stripe,
            owned: self.owned,
            state: ground.address(self.state)?,
            start: self.start,
            count: self.count,
            keep: self.keep,
            share0: ground.address(self.share0)?,
            share1: ground.address(self.share1)?,
            share2: ground.address(self.share2)?,
            share3: ground.address(self.share3)?,
            conv: ground.address(self.conv)?,
            past: ground.address(self.past)?,
            history: ground.address(self.history)?,
            gated: ground.address(self.gated)?,
            wide: ground.address(self.wide)?,
        })
    }

    pub(crate) fn go(&self, of: &State, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_convolve)(&raw, queue) }, of.why)
    }
}
