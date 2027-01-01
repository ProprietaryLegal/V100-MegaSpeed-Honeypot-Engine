// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Proprietary Legal Intelligence LLC
use super::Block;
use std::arch::x86_64::*;

macro_rules! add {
    ($x:literal, $w:literal) => {
        concat!(
            "vpbroadcastq ymm8, [{x} + ", $x, "]\n",
            "vpmaddwd ymm9, ymm8, [{w} + ", $w, " + 0]\n",
            "vpaddd ymm0, ymm0, ymm9\n",
            "vpmaddwd ymm10, ymm8, [{w} + ", $w, " + 32]\n",
            "vpaddd ymm1, ymm1, ymm10\n",
            "vpmaddwd ymm11, ymm8, [{w} + ", $w, " + 64]\n",
            "vpaddd ymm2, ymm2, ymm11\n",
            "vpmaddwd ymm9, ymm8, [{w} + ", $w, " + 96]\n",
            "vpaddd ymm3, ymm3, ymm9\n",
            "vpmaddwd ymm10, ymm8, [{w} + ", $w, " + 128]\n",
            "vpaddd ymm4, ymm4, ymm10\n",
            "vpmaddwd ymm11, ymm8, [{w} + ", $w, " + 160]\n",
            "vpaddd ymm5, ymm5, ymm11\n",
            "vpmaddwd ymm9, ymm8, [{w} + ", $w, " + 192]\n",
            "vpaddd ymm6, ymm6, ymm9\n",
            "vpmaddwd ymm10, ymm8, [{w} + ", $w, " + 224]\n",
            "vpaddd ymm7, ymm7, ymm10\n",
        )
    };
}

macro_rules! end {
    ($s:literal, $at:literal) => {
        concat!(
            "vmulps ymm9, ymm8, [{power} + ", $at, "]\n",
            "vcvtdq2ps ", $s, ", ", $s, "\n",
            "vfmadd213ps ", $s, ", ymm9, [{acc} + ", $at, "]\n",
            "vmovaps [{acc} + ", $at, "], ", $s, "\n"
        )
    };
}

// One row of a strip decoded for the whole part. Each of its eight
// pairs serves all 32 columns. Every integer sum fits in i32, and the
// final scale, input step and FMA follow the order in the short product.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) fn add_row(
    input: &Block,
    weights: &[[__m256i; 8]; 8],
    power: &[__m256; 8],
    acc: &mut [__m256; 8],
) {
    // SAFETY: eight pairs and full groups of eight aligned vectors. Only the totals change.
    unsafe {
        std::arch::asm!(
            "vpbroadcastq ymm8, [{x}]",
            "vpmaddwd ymm0, ymm8, [{w} + 0]",
            "vpmaddwd ymm1, ymm8, [{w} + 32]",
            "vpmaddwd ymm2, ymm8, [{w} + 64]",
            "vpmaddwd ymm3, ymm8, [{w} + 96]",
            "vpmaddwd ymm4, ymm8, [{w} + 128]",
            "vpmaddwd ymm5, ymm8, [{w} + 160]",
            "vpmaddwd ymm6, ymm8, [{w} + 192]",
            "vpmaddwd ymm7, ymm8, [{w} + 224]",
            add!(8, 256), add!(16, 512), add!(24, 768), add!(32, 1024),
            add!(40, 1280), add!(48, 1536), add!(56, 1792),
            "vbroadcastss ymm8, [{x} + 64]",
            end!("ymm0", 0), end!("ymm1", 32), end!("ymm2", 64), end!("ymm3", 96),
            end!("ymm4", 128), end!("ymm5", 160), end!("ymm6", 192), end!("ymm7", 224),
            w = in(reg) weights.as_ptr(), x = in(reg) input,
            power = in(reg) power.as_ptr(), acc = in(reg) acc.as_mut_ptr(),
            out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _,
            out("ymm4") _, out("ymm5") _, out("ymm6") _, out("ymm7") _,
            out("ymm8") _, out("ymm9") _, out("ymm10") _, out("ymm11") _,
            options(nostack, preserves_flags),
        );
    }
}
