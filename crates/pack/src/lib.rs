// SPDX-License-Identifier: Apache-2.0
//! Checkpoints, weight images and the host half of loading.

mod bases;
pub mod deepseek;
pub mod deepseek_eyes;
mod fingerprint;
mod format;
mod ggml;
pub mod inkling;
mod layout;
mod load;
mod muse;
mod muse_eight;
mod muse_eyes;
pub mod nano;
mod plan;
pub mod planes;
pub mod qwen4;
pub mod qwen4_eyes;
pub mod safetensors;
mod scales;
mod sha;
mod twelve;
pub use sha::sha256;
mod write;
pub use format::{ALIGN, BLOCK, Head, Layout, Rank, STEP, Weight};
pub use load::{BadBlock, Block, Blocks, Crc32c, PAGE, Pack, aligned};
pub use muse_eyes::pack_with_pictures;
pub use write::{pack_checkpoint, pack_ranks};

use json::{At, Value};
use std::io::{self, ErrorKind};

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, message.into())
}

fn wrong(error: impl std::fmt::Display) -> io::Error {
    invalid(error.to_string())
}

// An offset is never a floating point value, even if rounding would make it fit.
fn integer(at: At<'_>) -> io::Result<usize> {
    if let Value::Number(n) = at.value
        && let Ok(i) = n.as_written().parse::<usize>()
    {
        return Ok(i);
    }
    Err(wrong(at.wrong("must be an unsigned integer")))
}

fn dimensions(at: At<'_>) -> io::Result<Vec<usize>> {
    at.list().map_err(wrong)?.into_iter().map(integer).collect()
}

fn elements(shape: &[usize]) -> io::Result<usize> {
    shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d).ok_or_else(|| invalid("shape overflows")))
}

fn leaf(name: &str) -> io::Result<&str> {
    if name.is_empty() || matches!(name, "." | "..") || name.contains(['/', '\\', '\0']) {
        return Err(invalid(format!("expected a local file name, got {name:?}")));
    }
    Ok(name)
}
