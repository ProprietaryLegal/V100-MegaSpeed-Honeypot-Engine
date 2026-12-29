// SPDX-License-Identifier: Apache-2.0
//! Hash the complete input, including skipped tensors. A leaf is at most
//! one block, so a checkpoint with a single huge shard still hashes in parallel.
use crate::plan::Source;
use crate::sha::{sha256, sha256_eight};
use crate::write::parallel;
use crate::{BLOCK, wrong};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::Result;
use std::os::unix::fs::FileExt;

enum Input<'a> {
    File(&'a File),
    Slice(&'a [u8]),
}

fn collect<'a>(all: &mut BTreeMap<String, Input<'a>>, prefix: &str, source: &'a Source) {
    all.insert(format!("{prefix}{}", source.config_name), Input::Slice(&source.raw));
    if let Some((name, index)) = &source.checkpoint.index {
        all.insert(format!("{prefix}{name}"), Input::Slice(index));
    }
    for (name, file) in &source.checkpoint.files {
        all.insert(format!("{prefix}{name}"), Input::File(file));
    }
}

pub(crate) fn fingerprint(
    src: &Source,
    draft: Option<&Source>,
    assets: &[(&str, Vec<u8>)],
    threads: usize,
) -> Result<String> {
    with_files(src, draft, assets, &[], threads)
}

/// `more`: files that are neither of the checkpoint nor of the drafter.
pub(crate) fn with_files(
    src: &Source,
    draft: Option<&Source>,
    assets: &[(&str, Vec<u8>)],
    more: &[(String, &File)],
    threads: usize,
) -> Result<String> {
    let mut inputs = BTreeMap::new();
    inputs.extend(more.iter().map(|(name, file)| (name.clone(), Input::File(file))));
    collect(&mut inputs, "", src);
    if let Some(d) = draft {
        collect(&mut inputs, "drafter/", d);
    }
    for (name, bytes) in assets {
        inputs.insert(name.to_string(), Input::Slice(bytes));
    }
    let mut manifest = Vec::new();
    for (name, input) in inputs {
        let len = match input {
            Input::File(file) => usize::try_from(file.metadata()?.len()).map_err(wrong)?,
            Input::Slice(bytes) => bytes.len(),
        };
        manifest.extend_from_slice(&(name.len() as u64).to_le_bytes());
        manifest.extend_from_slice(name.as_bytes());
        manifest.extend_from_slice(&(len as u64).to_le_bytes());
        // Eight leaves at a time, as long as eight whole ones are left.
        let hashes = parallel(threads, len.div_ceil(8 * BLOCK), |index, buf: &mut Vec<u8>| {
            let offset = index * 8 * BLOCK;
            let size = (8 * BLOCK).min(len - offset);
            let data = match input {
                Input::File(file) => {
                    buf.resize(size, 0);
                    file.read_exact_at(buf, offset as u64)?;
                    buf.as_slice()
                }
                Input::Slice(bytes) => &bytes[offset..offset + size],
            };
            Ok(match data.as_chunks::<BLOCK>() {
                ([a, b, c, d, e, f, g, h], []) => sha256_eight([a, b, c, d, e, f, g, h]).to_vec(),
                _ => data.chunks(BLOCK).map(sha256).collect(),
            })
        })?;
        manifest.extend_from_slice(hashes.concat().as_flattened());
    }
    Ok(sha256(&manifest).iter().map(|b| format!("{b:02x}")).collect())
}
