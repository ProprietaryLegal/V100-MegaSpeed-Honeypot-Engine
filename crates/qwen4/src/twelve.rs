// SPDX-License-Identifier: Apache-2.0
//! Twelve-bit dense weight encoding and layout for Qwen4's one-card written round
//! (`kernels/links/qwen_twelve.cuh` + `kernels/common/twelve.cuh`).
//!
//! Three coalesced 1,536-byte unit layouts (`[3 loads][32 lanes][uint4]`):
//! - `Standard` (`[N/8][K/128][3][32][4] u32`): `delta.{in,out}`, `indexed.{in,o}`, `mixer.{down,up}`.
//! - `SharedUp` (`[64][4][4][3][32][4] u32`): `shared_expert.{gate,up}_proj` (`[512, 2048]`).
//! - `SharedDown` (`[64][16][3][32][4] u32`): `shared_expert.down_proj` (`[2048, 512]`, 1 card).

use crate::Sizes;
use crate::memory::Memory;
use doors::state;
use model::{Away, CardWriter, Lay, Spot};
use pack::{Head, Pack, qwen4::Mixer};
use std::ops::Range;

/// Minimum chat token room target on a 32 GB single card.
#[cfg(test)]
pub const ONE_CARD_MIN_TOKENS: u32 = 262_144;

/// Largest single expanded FP16 matrix (`delta.in_proj`: 12352 x 2048 x 2 = 48.25 MiB).
pub const MAX_EXPANDED: u64 = 12352 * 2048 * 2;
/// Tail bytes in `w.scratch` used to expand mixer `down`+`up` (8 MiB) or shared `gate`+`up`+`down` (6 MiB).
pub const TAIL_EXPANDED: u64 = 8 * 1024 * 1024;

/// Additional bytes needed in `w.scratch` for prompt expansion (0 for `capacity >= 512`).
pub fn extra_scratch(capacity: u32) -> u64 {
    let base = state::Lexical::scratch_bytes(capacity as i32).expect("lexical scratch");
    let mix_need = state::AddMix::scratch_bytes(capacity as i32).expect("add_mix scratch").next_multiple_of(256) + TAIL_EXPANDED;
    base.max(MAX_EXPANDED).max(mix_need) - base
}

/// Raw file byte ranges of all dense FP16 matrices replaced by twelve-bit codes on one card.
/// These ranges stay in `Part::away()` and are never allocated on the card or sent over PCIe.
pub fn away(head: &Head, sizes: &Sizes, count: usize) -> Result<Away, String> {
    let mut ranges: Vec<Range<u64>> = Vec::with_capacity(count * 12 + 2);
    let mut add = |name: &str| -> Result<(), String> {
        let w = head.weight(name).map_err(|e| e.to_string())?;
        ranges.push(w.offset as u64..(w.offset + w.bytes) as u64);
        Ok(())
    };
    for (i, kind) in sizes.layers[..count].iter().enumerate() {
        let base = format!("layers.{i}");
        if i != 1 {
            add(&format!("{base}.attn_hyper_connection.input_mix_weight_down.weight"))?;
            add(&format!("{base}.attn_hyper_connection.input_mix_weight_up.weight"))?;
        }
        match kind {
            Mixer::Delta => {
                for p in ["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj"] {
                    add(&format!("{base}.linear_attn.{p}.weight"))?;
                }
            }
            Mixer::Indexed => {
                for p in ["q_proj", "k_proj", "v_proj", "indexer.index_qk_proj", "o_proj"] {
                    add(&format!("{base}.self_attn.{p}.weight"))?;
                }
            }
        }
        add(&format!("{base}.mlp_hyper_connection.input_mix_weight_down.weight"))?;
        add(&format!("{base}.mlp_hyper_connection.input_mix_weight_up.weight"))?;
        for p in ["gate_proj", "up_proj", "down_proj"] {
            add(&format!("{base}.mlp.shared_expert.{p}.weight"))?;
        }
    }
    add("hyper_connection_mixer.input_mix_weight_down.weight")?;
    add("hyper_connection_mixer.input_mix_weight_up.weight")?;
    Ok(Away::new(ranges))
}

const SEAT_LINE: [usize; 32] = {
    let mut a = [0; 32];
    let mut l = 0;
    while l < 32 {
        a[l] = (l & 3) + (l >> 4) * 4;
        l += 1;
    }
    a
};
const SEAT_GROUP: [usize; 32] = {
    let mut a = [0; 32];
    let mut l = 0;
    while l < 32 {
        a[l] = (l >> 2) & 3;
        l += 1;
    }
    a
};

/// Convert an unsigned FP16 magnitude (sign bit 0, non-NaN/Inf) to f32.
#[inline]
fn fp16_mag_to_f32(mag: u16) -> f32 {
    let exp = u32::from(mag >> 10);
    let mant = u32::from(mag & 0x3ff);
    if exp == 0 {
        (mant as f32) * f32::from_bits((127 - 24) << 23)
    } else {
        f32::from_bits(((exp + 112) << 23) | (mant << 13))
    }
}

/// Single-rounding 12-bit FP16 magnitude code (bits 14 and 0..2 zero) for `mag * 2^(3 - by)`.
/// Matches `crates/pack/src/twelve.rs` on every finite BF16 and extends cleanly to arbitrary FP16.
#[inline]
fn code_mag(mag: u16, by: u16) -> u16 {
    let x = fp16_mag_to_f32(mag);
    let sub_cut = 2.0_f32.powi(i32::from(by) - 17);
    if x < sub_cut {
        let units = (x / 2.0_f32.powi(i32::from(by) - 24)).round_ties_even() as u16;
        return units << 3;
    }
    let scaled = x * 2.0_f32.powi(3 - i32::from(by));
    // Scaled is normal in FP16 (>= 2^-14). Convert f32 -> FP16 mantissa rounded to 7 bits (ties-to-even).
    let bits = scaled.to_bits();
    let e32 = ((bits >> 23) & 0xff) as i32;
    let e16 = (e32 - 112) as u16; // >= 1
    let m23 = bits & 0x7f_ffff;
    // Keep top 7 bits of m23 (bits 22..16); round on bits 15..0 (ties-to-even).
    let top = (m23 >> 16) as u16;
    let rem = m23 & 0xffff;
    let inc = u16::from(rem > 0x8000 || (rem == 0x8000 && (top & 1) == 1));
    ((e16 << 10) | (top << 3)) + (inc << 3)
}

#[inline]
fn build_lut(by: u16) -> Box<[u16; 32768]> {
    let mut lut = vec![0u16; 32768].into_boxed_slice();
    for mag in 0..0x7c00u16 {
        lut[usize::from(mag)] = code_mag(mag, by);
    }
    lut.try_into().expect("32768 entries")
}

/// Find the smallest matrix exponent `by` such that all FP16 weights encode with bit 14 == 0.
pub fn exponent(bytes: &[u8]) -> Result<u16, String> {
    let mut max_mag = 0u16;
    for chunk in bytes.as_chunks::<2>().0 {
        let mag = u16::from_le_bytes(*chunk) & 0x7fff;
        if mag >= 0x7c00 {
            return Err("non-finite FP16 weight in twelve-bit encoder".into());
        }
        if mag > max_mag {
            max_mag = mag;
        }
    }
    let mut by = (max_mag >> 10).saturating_sub(12);
    while by < 19 && code_mag(max_mag, by) >= 0x4000 {
        by += 1;
    }
    if by >= 19 {
        return Err("weight exceeds twelve-bit range".into());
    }
    Ok(by)
}

#[inline(always)]
fn pack_eight(v: [u16; 8]) -> [u32; 3] {
    let a = u32::from(v[0]) | (u32::from(v[1]) << 16);
    let b = u32::from(v[2]) | (u32::from(v[3]) << 16);
    let c = u32::from(v[4]) | (u32::from(v[5]) << 16);
    let d = u32::from(v[6]) | (u32::from(v[7]) << 16);
    [
        (a & 0xa7e0_a7e0) | (b & 0x1f58_1f58).rotate_left(8),
        (c & 0xa7e0_a7e0) | (d & 0x1f58_1f58).rotate_left(8),
        (a & 0x1818_1818)
            | (b & 0xa0a0_a0a0)
            | (c & 0x1818_1818).rotate_left(30)
            | (d & 0xa0a0_a0a0).rotate_left(1),
    ]
}

#[inline(always)]
fn write_lane_unit(unit: &mut [u8; 1536], lane: usize, words: [u32; 12]) {
    let p0 = lane * 16;
    let p1 = (32 + lane) * 16;
    let p2 = (64 + lane) * 16;
    for k in 0..4 {
        unit[p0 + k * 4..p0 + k * 4 + 4].copy_from_slice(&words[k].to_le_bytes());
        unit[p1 + k * 4..p1 + k * 4 + 4].copy_from_slice(&words[4 + k].to_le_bytes());
        unit[p2 + k * 4..p2 + k * 4 + 4].copy_from_slice(&words[8 + k].to_le_bytes());
    }
}

#[inline(always)]
fn read_eight_coded(src: &[u8], byte_off: usize, lut: &[u16; 32768]) -> [u16; 8] {
    let slice = &src[byte_off..byte_off + 16];
    std::array::from_fn(|k| {
        let bits = u16::from_le_bytes([slice[2 * k], slice[2 * k + 1]]);
        (bits & 0x8000) | lut[usize::from(bits & 0x7fff)]
    })
}

/// Encode FP16 `[rows, cols]` (`rows % 8 == 0`, `cols % 128 == 0`) into `[rows/8][cols/128][3][32][4] u32`.
/// Returns `scale = 2^(by - 3)`.
pub fn encode_standard(src: &[u8], rows: usize, cols: usize, dst: &mut [u8]) -> Result<f32, String> {
    assert!(rows % 8 == 0 && cols % 128 == 0);
    assert_eq!(src.len(), rows * cols * 2);
    assert_eq!(dst.len(), rows * cols * 3 / 2);
    let by = exponent(src)?;
    let lut = build_lut(by);
    let row_bytes = cols * 2;
    let units_per_strip = cols / 128;
    let units = dst.as_chunks_mut::<1536>().0;
    for strip in 0..rows / 8 {
        let row_base = strip * 8;
        for u in 0..units_per_strip {
            let unit = &mut units[strip * units_per_strip + u];
            let col_base = u * 128;
            for lane in 0..32 {
                let row = row_base + SEAT_LINE[lane];
                let group = SEAT_GROUP[lane];
                let mut w = [0u32; 12];
                for j in 0..4 {
                    let col = col_base + (4 * j + group) * 8;
                    let packed = pack_eight(read_eight_coded(src, row * row_bytes + col * 2, &lut));
                    w[3 * j] = packed[0];
                    w[3 * j + 1] = packed[1];
                    w[3 * j + 2] = packed[2];
                }
                write_lane_unit(unit, lane, w);
            }
        }
    }
    Ok(2.0_f32.powi(i32::from(by) - 3))
}

/// Encode shared expert `gate_proj` or `up_proj` `[512, 2048]` into `[64][4][4][3][32][4] u32`.
pub fn encode_shared_up(src: &[u8], dst: &mut [u8]) -> Result<f32, String> {
    const ROWS: usize = 512;
    const COLS: usize = 2048;
    assert_eq!(src.len(), ROWS * COLS * 2);
    assert_eq!(dst.len(), ROWS * COLS * 3 / 2);
    let by = exponent(src)?;
    let lut = build_lut(by);
    let row_bytes = COLS * 2;
    let units = dst.as_chunks_mut::<1536>().0;
    for col_strip in 0..64 {
        for warp4 in 0..4 {
            for u in 0..4 {
                let unit = &mut units[(col_strip * 4 + warp4) * 4 + u];
                for lane in 0..32 {
                    let row = col_strip * 8 + SEAT_LINE[lane];
                    let piece = warp4 * 4 + SEAT_GROUP[lane];
                    let mut w = [0u32; 12];
                    for j in 0..4 {
                        let col = (piece * 16 + u * 4 + j) * 8;
                        let packed = pack_eight(read_eight_coded(src, row * row_bytes + col * 2, &lut));
                        w[3 * j] = packed[0];
                        w[3 * j + 1] = packed[1];
                        w[3 * j + 2] = packed[2];
                    }
                    write_lane_unit(unit, lane, w);
                }
            }
        }
    }
    Ok(2.0_f32.powi(i32::from(by) - 3))
}

/// Encode shared expert `down_proj` `[2048, 512]` into `[64][16][3][32][4] u32` (one card, 4 slices per unit).
pub fn encode_shared_down(src: &[u8], dst: &mut [u8]) -> Result<f32, String> {
    const ROWS: usize = 2048;
    const COLS: usize = 512;
    assert_eq!(src.len(), ROWS * COLS * 2);
    assert_eq!(dst.len(), ROWS * COLS * 3 / 2);
    let by = exponent(src)?;
    let lut = build_lut(by);
    let row_bytes = COLS * 2;
    let units = dst.as_chunks_mut::<1536>().0;
    for panel in 0..64 {
        for warp in 0..16 {
            let unit = &mut units[panel * 16 + warp];
            for lane in 0..32 {
                let row = panel * 32 + SEAT_GROUP[lane] * 8 + SEAT_LINE[lane];
                let mut w = [0u32; 12];
                for s in 0..4 {
                    let col = (s * 16 + warp) * 8;
                    let packed = pack_eight(read_eight_coded(src, row * row_bytes + col * 2, &lut));
                    w[3 * s] = packed[0];
                    w[3 * s + 1] = packed[1];
                    w[3 * s + 2] = packed[2];
                }
                write_lane_unit(unit, lane, w);
            }
        }
    }
    Ok(2.0_f32.powi(i32::from(by) - 3))
}

#[derive(Clone, Copy)]
pub enum Layout {
    Standard { rows: usize, cols: usize },
    SharedUp,
    SharedDown,
}

#[derive(Clone, Copy)]
pub struct Coded {
    pub spot: Spot,
    pub scale: f32,
}

#[derive(Clone, Copy)]
pub struct MixCoded {
    pub down: Coded,
    pub up: Coded,
}

#[derive(Clone, Copy)]
pub struct SharedCoded {
    pub gate: Coded,
    pub up: Coded,
    pub down: Coded,
}

pub struct LayerCoded {
    pub read: Option<MixCoded>,
    pub projection: Coded,
    pub out: Coded,
    pub feed: MixCoded,
    pub shared: SharedCoded,
}

struct Job {
    file_offset: usize,
    raw_bytes: usize,
    dst: Spot,
    layout: Layout,
}

/// Twelve-bit dense matrices for both written rounds and prompt passes on one card.
pub struct Twelve {
    pub layers: Vec<LayerCoded>,
    pub last: MixCoded,
    jobs: Vec<Job>,
}

fn span_of(head: &Head, names: &[&str]) -> Result<(usize, usize), String> {
    let first = head.weight(names[0]).map_err(|e| e.to_string())?;
    let start = first.offset;
    let mut end = start + first.bytes;
    for &name in &names[1..] {
        let next = head.weight(name).map_err(|e| e.to_string())?;
        if next.offset != end {
            return Err(format!("gap before {name} in twelve-bit projection"));
        }
        end += next.bytes;
    }
    Ok((start, end - start))
}

impl Twelve {
    /// Total device bytes needed for `layers` layers (3/4 Delta, 1/4 Indexed, 2*layers Mixers excluding layers.1.attn_hc, `layers` Shared experts).
    pub fn bytes(layers: usize) -> u64 {
        let deltas = (layers / 4 * 3) as u64;
        let indexed = (layers / 4) as u64;
        let mixers = (2 * layers + usize::from(layers <= 1)) as u64;
        let shared = layers as u64;
        let delta_b = (12352 * 2048 + 2048 * 4096) * 3 / 2;
        let indexed_b = (9856 * 2048 + 2048 * 4096) * 3 / 2;
        let mixer_b = (256 * 8192 + 8192 * 256) * 3 / 2;
        let shared_b = (512 * 2048 * 2 + 2048 * 512) * 3 / 2;
        deltas * delta_b + indexed * indexed_b + mixers * mixer_b + shared * shared_b
    }

    pub fn new(head: &Head, sizes: &Sizes, count: usize, lay: &mut Lay, kept: &mut Vec<Spot>) -> Result<Self, String> {
        let mut jobs = Vec::with_capacity(count * 9 + 2);
        let mut reserve = |names: &[&str], layout: Layout| -> Result<Coded, String> {
            let (file_offset, raw_bytes) = span_of(head, names)?;
            let bytes = (raw_bytes as u64) / 4 * 3;
            let spot = lay.take(bytes);
            kept.push(spot);
            jobs.push(Job { file_offset, raw_bytes, dst: spot, layout });
            Ok(Coded { spot, scale: 1.0 })
        };
        let mut layers = Vec::with_capacity(count);
        for (i, kind) in sizes.layers[..count].iter().enumerate() {
            let base = format!("layers.{i}");
            let read = if i != 1 {
                let d = format!("{base}.attn_hyper_connection.input_mix_weight_down.weight");
                let u = format!("{base}.attn_hyper_connection.input_mix_weight_up.weight");
                Some(MixCoded {
                    down: reserve(&[&d], Layout::Standard { rows: 256, cols: 8192 })?,
                    up: reserve(&[&u], Layout::Standard { rows: 8192, cols: 256 })?,
                })
            } else {
                None
            };
            let (projection, out) = match kind {
                Mixer::Delta => {
                    let p0 = format!("{base}.linear_attn.in_proj_qkv.weight");
                    let p1 = format!("{base}.linear_attn.in_proj_z.weight");
                    let p2 = format!("{base}.linear_attn.in_proj_b.weight");
                    let p3 = format!("{base}.linear_attn.in_proj_a.weight");
                    let po = format!("{base}.linear_attn.out_proj.weight");
                    (
                        reserve(&[&p0, &p1, &p2, &p3], Layout::Standard { rows: 12352, cols: 2048 })?,
                        reserve(&[&po], Layout::Standard { rows: 2048, cols: 4096 })?,
                    )
                }
                Mixer::Indexed => {
                    let p0 = format!("{base}.self_attn.q_proj.weight");
                    let p1 = format!("{base}.self_attn.k_proj.weight");
                    let p2 = format!("{base}.self_attn.v_proj.weight");
                    let p3 = format!("{base}.self_attn.indexer.index_qk_proj.weight");
                    let po = format!("{base}.self_attn.o_proj.weight");
                    (
                        reserve(&[&p0, &p1, &p2, &p3], Layout::Standard { rows: 9856, cols: 2048 })?,
                        reserve(&[&po], Layout::Standard { rows: 2048, cols: 4096 })?,
                    )
                }
            };
            let fd = format!("{base}.mlp_hyper_connection.input_mix_weight_down.weight");
            let fu = format!("{base}.mlp_hyper_connection.input_mix_weight_up.weight");
            let feed = MixCoded {
                down: reserve(&[&fd], Layout::Standard { rows: 256, cols: 8192 })?,
                up: reserve(&[&fu], Layout::Standard { rows: 8192, cols: 256 })?,
            };
            let sg = format!("{base}.mlp.shared_expert.gate_proj.weight");
            let su = format!("{base}.mlp.shared_expert.up_proj.weight");
            let sd = format!("{base}.mlp.shared_expert.down_proj.weight");
            let shared = SharedCoded {
                gate: reserve(&[&sg], Layout::SharedUp)?,
                up: reserve(&[&su], Layout::SharedUp)?,
                down: reserve(&[&sd], Layout::SharedDown)?,
            };
            layers.push(LayerCoded { read, projection, out, feed, shared });
        }
        let last = MixCoded {
            down: reserve(&["hyper_connection_mixer.input_mix_weight_down.weight"], Layout::Standard { rows: 256, cols: 8192 })?,
            up: reserve(&["hyper_connection_mixer.input_mix_weight_up.weight"], Layout::Standard { rows: 8192, cols: 256 })?,
        };
        Ok(Self { layers, last, jobs })
    }
}

/// Encode all twelve-bit dense matrices in parallel from `pack` and stream them straight to card memory.
/// Uses a bounded channel so CPU encoding overlaps GPU upload with zero wave barriers and no leaked host memory.
pub(crate) fn load_card(m: &mut Memory, pack: &Pack, write: &mut CardWriter<'_>) -> Result<(), String> {
    let Some(twelve) = m.twelve.as_mut() else { return Ok(()) };
    let jobs = &twelve.jobs;
    let threads = std::thread::available_parallelism().map_err(|e| e.to_string())?.get().clamp(1, 16);
    let mut scales = vec![0.0_f32; jobs.len()];
    let next = std::sync::atomic::AtomicUsize::new(0);
    let stop = std::sync::atomic::AtomicBool::new(false);
    type Encoded = Result<(usize, f32, Vec<u8>), String>;
    let (tx, rx) = std::sync::mpsc::sync_channel::<Encoded>(threads.min(8));
    let mut write_err: Option<String> = None;
    std::thread::scope(|scope| {
        let next = &next;
        let stop = &stop;
        for _ in 0..threads.min(jobs.len()) {
            let tx = tx.clone();
            scope.spawn(move || {
                let mut raw = Vec::new();
                while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                    let idx = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if idx >= jobs.len() {
                        break;
                    }
                    let job = &jobs[idx];
                    raw.resize(job.raw_bytes, 0);
                    if let Err(e) = pack.read_at(job.file_offset, &mut raw) {
                        let _ = tx.send(Err(format!("read pack offset {}: {e}", job.file_offset)));
                        stop.store(true, std::sync::atomic::Ordering::Relaxed);
                        break;
                    }
                    let mut dst = vec![0u8; job.dst.bytes as usize];
                    let res = match job.layout {
                        Layout::Standard { rows, cols } => encode_standard(&raw, rows, cols, &mut dst),
                        Layout::SharedUp => encode_shared_up(&raw, &mut dst),
                        Layout::SharedDown => encode_shared_down(&raw, &mut dst),
                    };
                    match res {
                        Ok(scale) => {
                            if tx.send(Ok((idx, scale, dst))).is_err() {
                                break;
                            }
                        }
                        Err(e) => {
                            let _ = tx.send(Err(e));
                            stop.store(true, std::sync::atomic::Ordering::Relaxed);
                            break;
                        }
                    }
                }
            });
        }
        drop(tx);
        for item in rx {
            match item {
                Ok((idx, scale, bytes)) => {
                    scales[idx] = scale;
                    if let Err(e) = write(jobs[idx].dst, &bytes) {
                        stop.store(true, std::sync::atomic::Ordering::Relaxed);
                        write_err = Some(e);
                        break;
                    }
                }
                Err(e) => {
                    stop.store(true, std::sync::atomic::Ordering::Relaxed);
                    write_err = Some(e);
                    break;
                }
            }
        }
    });
    if let Some(e) = write_err {
        return Err(e);
    }
    let mut k = 0;
    for layer in &mut twelve.layers {
        if let Some(read) = &mut layer.read {
            read.down.scale = scales[k];
            read.up.scale = scales[k + 1];
            k += 2;
        }
        layer.projection.scale = scales[k];
        layer.out.scale = scales[k + 1];
        layer.feed.down.scale = scales[k + 2];
        layer.feed.up.scale = scales[k + 3];
        layer.shared.gate.scale = scales[k + 4];
        layer.shared.up.scale = scales[k + 5];
        layer.shared.down.scale = scales[k + 6];
        k += 7;
    }
    twelve.last.down.scale = scales[k];
    twelve.last.up.scale = scales[k + 1];
    assert_eq!(k + 2, scales.len());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn open_three(first: u32, second: u32, both: u32) -> [u16; 8] {
        let r0 = (first & 0xa7e0_a7e0) | (both & 0x1818_1818);
        let r1 = (first.rotate_left(24) & 0x1f58_1f58) | (both & 0xa0a0_a0a0);
        let r2 = (second & 0xa7e0_a7e0) | (both.rotate_left(2) & 0x1818_1818);
        let r3 = (second.rotate_left(24) & 0x1f58_1f58) | (both.rotate_left(31) & 0xa0a0_a0a0);
        let pairs = [r0, r1, r2, r3];
        std::array::from_fn(|i| ((pairs[i / 2] >> ((i % 2) * 16)) & 0xffff) as u16)
    }

    fn read_unit_lane(unit: &[u8], lane: usize) -> [u32; 12] {
        let mut w = [0u32; 12];
        for load in 0..3 {
            let base = (load * 32 + lane) * 16;
            for k in 0..4 {
                w[load * 4 + k] = u32::from_le_bytes(unit[base + k * 4..base + k * 4 + 4].try_into().unwrap());
            }
        }
        w
    }

    #[test]
    fn code_mag_obeys_single_rounding_for_every_finite_fp16() {
        for by in 0..=18u16 {
            let step = 2.0_f32.powi(i32::from(by) - 24);
            let limit = 2.0_f32.powi(i32::from(by) - 2);
            for mag in 0..0x7c00u16 {
                let x = fp16_mag_to_f32(mag);
                if x >= limit {
                    continue;
                }
                let h = code_mag(mag, by);
                if h >= 0x4000 {
                    // Only possible for non-BF16 FP16 right below 2^(by-2), where exponent() bumps `by`.
                    assert!(mag & 7 != 0);
                    continue;
                }
                assert_eq!(h & 0x4007, 0);
                let rec = fp16_mag_to_f32(h) * 2.0_f32.powi(i32::from(by) - 3);
                if x < 2.0_f32.powi(i32::from(by) - 17) {
                    assert_eq!(rec, (x / step).round_ties_even() * step, "subnormal mag={mag:#x} by={by}");
                } else {
                    let err = (rec - x).abs();
                    // At most half of a 7-bit mantissa ULP = x * 2^-8 (or 2^-8 of binade).
                    let binade = 2.0_f32.powi(x.log2().floor() as i32);
                    assert!(err <= binade * 2.0_f32.powi(-8) + 1e-12, "normal mag={mag:#x} by={by} err={err}");
                }
            }
        }
    }

    #[test]
    fn pack_matches_format_example() {
        let weights = [1.0_f32, -2.0, 0.5, 0.75, -0.125, 3.0, 2.0_f32.powi(-10), -1.5];
        let lut = build_lut(4);
        let to_fp16 = |x: f32| -> u16 {
            let b = x.to_bits();
            let sign = ((b >> 16) & 0x8000) as u16;
            let e = (((b >> 23) & 0xff) as i32) - 112;
            let m = ((b >> 13) & 0x3ff) as u16;
            sign | ((e as u16) << 10) | m
        };
        let coded = weights.map(|x| {
            let h = to_fp16(x);
            (h & 0x8000) | lut[usize::from(h & 0x7fff)]
        });
        assert_eq!(coded, [0x3800, 0xbc00, 0x3400, 0x3600, 0xac00, 0x3e00, 0x1000, 0xba00]);
        assert_eq!(pack_eight(coded), [0xa414_2016, 0x2610_a41a, 0x7e00_3a01]);
    }

    #[test]
    fn roundtrip_all_three_layouts() {
        // Deterministic BF16-exact FP16 generator (bits 0..2 zero, small normal magnitudes).
        let make = |n: usize| -> Vec<u8> {
            let mut out = Vec::with_capacity(n * 2);
            let mut s = 0x1234_5678u32;
            for _ in 0..n {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                let sign = ((s >> 31) as u16) << 15;
                let exp = 10 + ((s >> 28) & 5) as u16; // 10..15 (2^-5 .. 1.99)
                let mant = (((s >> 16) & 0x7f) as u16) << 3;
                out.extend_from_slice(&(sign | (exp << 10) | mant).to_le_bytes());
            }
            out
        };

        // 1. Standard [16, 256]
        let src = make(16 * 256);
        let mut dst = vec![0u8; 16 * 256 * 3 / 2];
        let scale = encode_standard(&src, 16, 256, &mut dst).unwrap();
        let by = (scale.log2().round() as i32 + 3) as u16;
        let lut = build_lut(by);
        for strip in 0..2 {
            for u in 0..2 {
                let unit = &dst[(strip * 2 + u) * 1536..(strip * 2 + u + 1) * 1536];
                for lane in 0..32 {
                    let w = read_unit_lane(unit, lane);
                    let row = strip * 8 + SEAT_LINE[lane];
                    let group = SEAT_GROUP[lane];
                    for j in 0..4 {
                        let got = open_three(w[3 * j], w[3 * j + 1], w[3 * j + 2]);
                        let want = read_eight_coded(&src, (row * 256 + u * 128 + (4 * j + group) * 8) * 2, &lut);
                        assert_eq!(got, want, "standard strip={strip} u={u} lane={lane} j={j}");
                    }
                }
            }
        }

        // 2. SharedUp [512, 2048]
        let src_up = make(512 * 2048);
        let mut dst_up = vec![0u8; 512 * 2048 * 3 / 2];
        let scale_up = encode_shared_up(&src_up, &mut dst_up).unwrap();
        let lut_up = build_lut((scale_up.log2().round() as i32 + 3) as u16);
        for col_strip in [0, 31, 63] {
            for warp4 in 0..4 {
                for u in 0..4 {
                    let idx = (col_strip * 4 + warp4) * 4 + u;
                    let unit = &dst_up[idx * 1536..(idx + 1) * 1536];
                    for lane in 0..32 {
                        let w = read_unit_lane(unit, lane);
                        let row = col_strip * 8 + SEAT_LINE[lane];
                        let piece = warp4 * 4 + SEAT_GROUP[lane];
                        for j in 0..4 {
                            let got = open_three(w[3 * j], w[3 * j + 1], w[3 * j + 2]);
                            let want = read_eight_coded(&src_up, (row * 2048 + (piece * 16 + u * 4 + j) * 8) * 2, &lut_up);
                            assert_eq!(got, want, "shared_up col={col_strip} warp4={warp4} u={u} lane={lane} j={j}");
                        }
                    }
                }
            }
        }

        // 3. SharedDown [2048, 512]
        let src_dn = make(2048 * 512);
        let mut dst_dn = vec![0u8; 2048 * 512 * 3 / 2];
        let scale_dn = encode_shared_down(&src_dn, &mut dst_dn).unwrap();
        let lut_dn = build_lut((scale_dn.log2().round() as i32 + 3) as u16);
        for panel in [0, 31, 63] {
            for warp in [0, 7, 15] {
                let idx = panel * 16 + warp;
                let unit = &dst_dn[idx * 1536..(idx + 1) * 1536];
                for lane in 0..32 {
                    let w = read_unit_lane(unit, lane);
                    let row = panel * 32 + SEAT_GROUP[lane] * 8 + SEAT_LINE[lane];
                    for s in 0..4 {
                        let got = open_three(w[3 * s], w[3 * s + 1], w[3 * s + 2]);
                        let want = read_eight_coded(&src_dn, (row * 512 + (s * 16 + warp) * 8) * 2, &lut_dn);
                        assert_eq!(got, want, "shared_down panel={panel} warp={warp} lane={lane} s={s}");
                    }
                }
            }
        }
    }

    #[test]
    fn bind_real_tp1_timing_and_audit() {
        let Some(dir) = std::env::var_os("QWEN4_TWELVE_BENCH_DIR") else { return };
        let folder = std::path::Path::new(&dir);
        let pack = Pack::open(folder.join("rank0.hpk")).expect("open tp1 rank0.hpk");
        let head = pack.head();
        let sizes = crate::Sizes::read(&head.sizes).expect("read sizes");
        // Verify Away + Memory::new shrinks Plan::weights by 3,352.5 MiB and Plan::audit passes on written & prompt rounds!
        let mut mem = crate::memory::Memory::new(head, &sizes, 1024, 4096, sizes.layers.len(), 1, 0, None, true).expect("memory with twelve");
        assert_eq!(mem.away.bytes(), Twelve::bytes(sizes.layers.len()) / 3 * 4);
        assert_eq!(mem.plan.weights.bytes, head.data_bytes as u64 - mem.away.bytes());
        let mut streamed = 0u64;
        let t0 = std::time::Instant::now();
        load_card(&mut mem, &pack, &mut |spot, data| {
            assert_eq!(spot.bytes, data.len() as u64);
            streamed += spot.bytes;
            Ok(())
        })
        .expect("twelve::load_card");
        let dt = t0.elapsed();
        assert_eq!(streamed, Twelve::bytes(sizes.layers.len()));
        eprintln!(
            "MEASURED CPU parallel encode tp1 ({} matrices, {:.1} MiB 12-bit, {:.1} MiB FP16 away): {:.3} s ({:.2} GB/s FP16->12b)",
            mem.twelve.as_ref().unwrap().jobs.len(),
            streamed as f64 / 1048576.0,
            mem.away.bytes() as f64 / 1048576.0,
            dt.as_secs_f64(),
            (mem.away.bytes() as f64) / 1e9 / dt.as_secs_f64()
        );
        // Audit emitted steps for written round (1x8) and prompt passes (32, 64, 256, 4096 rows)!
        for batch in [
            crate::Batch(vec![crate::Shape::new(8, crate::End::Verify)]),
            crate::Batch(vec![crate::Shape::new(32, crate::End::Prompt { last: true, save: true })]),
            crate::Batch(vec![crate::Shape::new(64, crate::End::Prompt { last: true, save: true })]),
            crate::Batch(vec![crate::Shape::new(4096, crate::End::Prompt { last: true, save: true })]),
        ] {
            let steps = crate::round::steps(&mem, &batch, 0.005126953125);
            mem.plan.audit(&steps).unwrap_or_else(|e| panic!("Plan::audit failed for {:?}: {e}", batch));
        }

        // Verify Qwen4::fit room on 32 GB: 12-bit now SAVES 838 MiB and gives >= 262,144 tokens even at pass=4096, 8 chats!
        use model::Family;
        let qwen = crate::Qwen4::read(&[head]).expect("read qwen4");
        let room_32g = 32_494u64 << 20;
        for (pass, chats) in [(2048, 1), (2048, 8), (4096, 1), (4096, 4), (4096, 8)] {
            let fit = qwen
                .fit(room_32g, &model::Wishes { chats: Some(chats), pass: Some(units::Rows(pass)), drafts: Some(units::Rows(0)), ..Default::default() })
                .expect("fit 12-bit");
            assert!(fit.parts[0].memory.twelve.is_some(), "pass={pass} chats={chats} must use 12-bit");
            assert!(
                fit.settings.longest.0 >= ONE_CARD_MIN_TOKENS,
                "pass={pass} chats={chats} room {} < {ONE_CARD_MIN_TOKENS}",
                fit.settings.longest.0
            );
        }
    }
}
