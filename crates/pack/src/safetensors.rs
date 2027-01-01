// SPDX-License-Identifier: Apache-2.0
//! Index only the headers. A file tensor is an extent, and a memory tensor borrows its bytes.
use super::{dimensions, elements, integer, invalid, leaf, wrong};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{self, Result};
use std::os::unix::fs::FileExt;
use std::path::Path;

const MAX_HEADER: usize = 100_000_000;

macro_rules! types {
    ($($variant:ident : $spelling:literal => $bits:literal),* $(,)?) => {
        #[derive(Debug, Copy, Clone, PartialEq, Eq)]
        pub enum Dtype { $($variant),* }
        impl Dtype {
            pub fn name(self) -> &'static str {
                match self { $(Self::$variant => $spelling,)* }
            }
            fn parse(s: &str) -> Result<Self> {
                match s { $($spelling => Ok(Self::$variant),)*
                    _ => Err(invalid(format!("unknown safetensors dtype {s:?}"))),
                }
            }
            fn bits(self) -> usize {
                match self { $(Self::$variant => $bits,)* }
            }
        }
    };
}

types! {
    Bool: "BOOL" => 8, U8: "U8" => 8, I8: "I8" => 8,
    U16: "U16" => 16, I16: "I16" => 16, U32: "U32" => 32, I32: "I32" => 32,
    U64: "U64" => 64, I64: "I64" => 64, BF16: "BF16" => 16,
    F16: "F16" => 16, F32: "F32" => 32, F64: "F64" => 64,
    E4M3: "F8_E4M3" => 8, E5M2: "F8_E5M2" => 8, E8M0: "F8_E8M0" => 8,
    E4M3Fnuz: "F8_E4M3FNUZ" => 8, E5M2Fnuz: "F8_E5M2FNUZ" => 8, C64: "C64" => 64,
    F4: "F4" => 4, F6E2M3: "F6_E2M3" => 6, F6E3M2: "F6_E3M2" => 6,
}

#[derive(Debug)]
pub struct Extent {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    /// From the beginning of the shard, including its length field and header.
    pub offset: usize,
    pub bytes: usize,
}

fn header_size(count: [u8; 8], file_size: usize) -> Result<usize> {
    let n = usize::try_from(u64::from_le_bytes(count)).map_err(wrong)?;
    if n == 0 || n > MAX_HEADER || n + 8 > file_size {
        return Err(invalid(format!("invalid safetensors header length {n} in {file_size} bytes")));
    }
    Ok(n)
}

fn header(raw: &[u8], size: usize) -> Result<(BTreeMap<String, String>, BTreeMap<String, Extent>)> {
    if raw.first() != Some(&b'{') {
        return Err(invalid("safetensors header must start with '{'"));
    }
    let value = json::parse(raw).map_err(wrong)?;
    let mut meta = BTreeMap::new();
    let mut entries = BTreeMap::new();
    let mut spans = Vec::new();
    for (key, value) in value.at("header").object().map_err(wrong)?.iter() {
        let entry = value.at(key);
        if key == "__metadata__" {
            for (field, item) in entry.object().map_err(wrong)?.iter() {
                meta.insert(field.to_owned(), item.at(field).text().map_err(wrong)?.to_owned());
            }
            continue;
        }
        if key.is_empty() || entry.object().map_err(wrong)?.len() != 3 {
            return Err(invalid(format!("invalid tensor entry {key:?}")));
        }
        let dtype = Dtype::parse(entry.field("dtype").and_then(|d| d.text()).map_err(wrong)?)?;
        let shape = dimensions(entry.field("shape").map_err(wrong)?)?;
        let bits = elements(&shape)?.checked_mul(dtype.bits()).ok_or_else(|| invalid("tensor size overflows"))?;
        let parts = dimensions(entry.field("data_offsets").map_err(wrong)?)?;
        let &[begin, end] = parts.as_slice() else {
            return Err(invalid(format!("{key} needs two offsets")));
        };
        if !bits.is_multiple_of(8) || end.checked_sub(begin) != Some(bits / 8) || end > size - raw.len() - 8 {
            return Err(invalid(format!("{key} has invalid offsets {begin}..{end} for {dtype:?} {shape:?}")));
        }
        spans.push((begin, end, key));
        entries.insert(key.to_owned(), Extent { dtype, shape, bytes: bits / 8, offset: 8 + raw.len() + begin });
    }
    spans.sort_unstable();
    let mut next = 0;
    for (begin, end, name) in spans {
        if begin != next {
            return Err(invalid(format!("{name} starts at offset {begin}, expected {next}")));
        }
        next = end;
    }
    if next + raw.len() + 8 != size {
        return Err(invalid("safetensors offsets leave trailing data"));
    }
    Ok((meta, entries))
}

/// A validated view into a single shard the caller already holds.
pub struct Shard<'a> {
    data: &'a [u8],
    meta: BTreeMap<String, String>,
    entries: BTreeMap<String, Extent>,
}

impl<'a> Shard<'a> {
    pub fn parse(data: &'a [u8]) -> Result<Self> {
        let n = header_size(*data.first_chunk().ok_or_else(|| invalid("short shard"))?, data.len())?;
        let (meta, entries) = header(&data[8..8 + n], data.len())?;
        Ok(Self { data, meta, entries })
    }

    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.meta
    }

    pub fn keys(&self) -> impl ExactSizeIterator<Item = &str> {
        self.entries.keys().map(String::as_str)
    }

    pub fn get(&self, name: &str) -> Result<(&Extent, &'a [u8])> {
        let entry = self.entries.get(name).ok_or_else(|| missing(name))?;
        Ok((entry, &self.data[entry.offset..entry.offset + entry.bytes]))
    }
}

fn missing(name: &str) -> io::Error {
    invalid(format!("missing tensor {name}"))
}

#[derive(Clone, Copy)]
pub struct Tensor<'a> {
    file: &'a File,
    pub shard: &'a str,
    pub extent: &'a Extent,
}

impl Tensor<'_> {
    /// Read a byte range straight into the caller's final buffer or transform workspace.
    pub fn read_at(self, offset: usize, into: &mut [u8]) -> Result<()> {
        if offset > self.extent.bytes || into.len() > self.extent.bytes - offset {
            return Err(invalid(format!("read beyond tensor at {}+{}", self.shard, self.extent.offset)));
        }
        self.file.read_exact_at(into, (self.extent.offset + offset) as u64)
    }
}

pub struct Checkpoint {
    pub(crate) files: BTreeMap<String, File>,
    entries: BTreeMap<String, (String, Extent)>,
    pub(crate) index: Option<(String, Vec<u8>)>,
}

fn filename(path: &Path) -> Result<&str> {
    path.file_name().and_then(|s| s.to_str()).ok_or_else(|| invalid("invalid checkpoint file name"))
}

fn index(raw: &[u8]) -> Result<(BTreeMap<String, String>, Option<usize>)> {
    let value = json::parse(raw).map_err(wrong)?;
    let root = value.at("index");
    let mut map = BTreeMap::new();
    for (name, value) in root.field("weight_map").and_then(|a| a.object()).map_err(wrong)?.iter() {
        let file = leaf(value.at(name).text().map_err(wrong)?)?;
        if !file.ends_with(".safetensors") {
            return Err(invalid(format!("{name} has invalid shard {file:?}")));
        }
        map.insert(name.to_owned(), file.to_owned());
    }
    if map.is_empty() {
        return Err(invalid("empty weight_map"));
    }
    let total = match root.object().map_err(wrong)?.get("metadata") {
        None => None,
        Some(m) => m
            .at("metadata")
            .object()
            .map_err(wrong)?
            .get("total_size")
            .map(|s| integer(s.at("total_size")))
            .transpose()?,
    };
    Ok((map, total))
}

impl Checkpoint {
    /// A single safetensors file with a name fixed by the family's distribution.
    pub(crate) fn shard(path: &Path) -> Result<Self> {
        let name = filename(path)?.to_owned();
        let file = File::open(path).map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
        let (_, _, tensors) = read_header(&file, &name)?;
        let entries = tensors.into_iter().map(|(k, v)| (k, (name.clone(), v))).collect();
        Ok(Self { files: BTreeMap::from([(name, file)]), entries, index: None })
    }

    /// Tensors in files without a header of their own. Every extent must lie in its file.
    pub(crate) fn of(files: BTreeMap<String, File>, entries: BTreeMap<String, (String, Extent)>) -> Result<Self> {
        for (name, (file, e)) in &entries {
            let size = files.get(file).ok_or_else(|| invalid(format!("{name} lies in no file {file}")))?.metadata()?.len();
            if (e.offset + e.bytes) as u64 > size {
                return Err(invalid(format!("{name} ends behind {file}")));
            }
        }
        Ok(Self { files, entries, index: None })
    }

    /// Accept one shard, an index, or a directory with at most one index.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::read(path.as_ref(), None)
    }

    /// A publisher's exact index and independently counted tensor bytes.
    /// Check both even if the size advertised in the index happens to agree.
    pub(crate) fn pinned(path: &Path, digest: &str, bytes: usize) -> Result<Self> {
        Self::read(path, Some((digest, bytes)))
    }

    fn read(path: &Path, pinned: Option<(&str, usize)>) -> Result<Self> {
        let mut files = BTreeSet::new();
        let mut manifest = None;
        let directory = path.metadata()?.is_dir();
        let root = if directory { path } else { path.parent().ok_or_else(|| invalid("no checkpoint directory"))? };
        let mut add = |name: &str| -> Result<()> {
            if name.ends_with(".safetensors.index.json") {
                if manifest.replace(name.to_string()).is_some() {
                    return Err(invalid("ambiguous checkpoint, specify one index"));
                }
            } else if name.ends_with(".safetensors") {
                files.insert(name.to_owned());
            }
            Ok(())
        };
        if directory {
            for entry in root.read_dir()? {
                add(filename(&entry?.path())?)?;
            }
        } else {
            add(filename(path)?)?;
        }
        let mut result = Self { files: BTreeMap::new(), entries: BTreeMap::new(), index: None };
        let mut expected = None;
        let mut total = None;
        if let Some(name) = manifest {
            let path = root.join(&name);
            if path.metadata()?.len() > MAX_HEADER as u64 {
                return Err(invalid("oversize checkpoint index"));
            }
            let raw = fs::read(&path)?;
            let (map, bytes) = index(&raw)?;
            let indexed = map.values().cloned().collect();
            if directory && files != indexed {
                return Err(invalid(format!("index and shard files differ in {}", root.display())));
            }
            files = indexed;
            expected = Some(map);
            total = if let Some((digest, payload)) = pinned {
                if crate::sha256(&raw).iter().map(|b| format!("{b:02x}")).collect::<String>() != digest {
                    return Err(invalid(format!("{name}: index differs from the pinned release")));
                }
                Some(payload)
            } else {
                bytes
            };
            result.index = Some((name, raw));
        } else if pinned.is_some() {
            return Err(invalid("expected a pinned index"));
        }
        if files.is_empty() {
            return Err(invalid(format!("no safetensors in {}", path.display())));
        }
        let (mut data_size, mut disk_size) = (0usize, 0usize);
        for name in files {
            let file = File::open(root.join(&name)).map_err(|e| io::Error::new(e.kind(), format!("{name}: {e}")))?;
            let (size, n, parsed) = read_header(&file, &name)?;
            for (key, extent) in parsed {
                if let Some(map) = &mut expected
                    && map.remove(&key).as_ref() != Some(&name)
                {
                    return Err(invalid(format!("index disagrees on {key} in {name}")));
                }
                if result.entries.insert(key.clone(), (name.clone(), extent)).is_some() {
                    return Err(invalid(format!("duplicate tensor {key}")));
                }
            }
            disk_size = disk_size.checked_add(size).ok_or_else(|| invalid("checkpoint too large"))?;
            data_size += size - n - 8;
            result.files.insert(name, file);
        }
        if let Some(map) = expected
            && let Some((key, name)) = map.first_key_value()
        {
            return Err(invalid(format!("index lists missing {key} in {name}")));
        }
        // Muse counts shard headers in total_size. Its drafter counts tensor bytes only.
        if let Some(n) = total
            && n != data_size
            && (pinned.is_some() || n != disk_size)
        {
            return Err(invalid(format!(
                "index total_size {n} disagrees with {data_size} data bytes in {disk_size} file bytes"
            )));
        }
        Ok(result)
    }

    pub fn contains(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    pub fn get(&self, name: &str) -> Result<Tensor<'_>> {
        let (shard, extent) = self.entries.get(name).ok_or_else(|| missing(name))?;
        Ok(Tensor { file: &self.files[shard], shard, extent })
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = (&str, Tensor<'_>)> {
        self.entries
            .iter()
            .map(|(name, (shard, extent))| (name.as_str(), Tensor { file: &self.files[shard], shard, extent }))
    }
}

pub(crate) fn read_shard_header(file: &File, name: &str) -> Result<(BTreeMap<String, String>, BTreeMap<String, Extent>)> {
    let size = usize::try_from(file.metadata()?.len()).map_err(wrong)?;
    let mut count = [0u8; 8];
    file.read_exact_at(&mut count, 0)?;
    let n = header_size(count, size)?;
    let mut raw = vec![0u8; n];
    file.read_exact_at(&mut raw, 8)?;
    header(&raw, size).map_err(|e| invalid(format!("{name}: {e}")))
}

fn read_header(file: &File, name: &str) -> Result<(usize, usize, BTreeMap<String, Extent>)> {
    let size = usize::try_from(file.metadata()?.len()).map_err(wrong)?;
    let mut count = [0u8; 8];
    file.read_exact_at(&mut count, 0)?;
    let n = header_size(count, size)?;
    let mut raw = vec![0u8; n];
    file.read_exact_at(&mut raw, 8)?;
    let (_, parsed) = header(&raw, size).map_err(|e| invalid(format!("{name}: {e}")))?;
    Ok((size, n, parsed))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extents_are_exact_and_borrow_the_source() {
        // First entry in Muse shard 1, with its payload.
        let entry = r#""lm_head.weight_scale_2":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}"#;
        let bytes = 0.00081380206f32.to_le_bytes();
        let file = |entry: &str| {
            let header = format!("{{{entry}}}");
            [(header.len() as u64).to_le_bytes().as_slice(), header.as_bytes(), &bytes].concat()
        };
        let data = file(entry);
        let shard = Shard::parse(&data).unwrap();
        let (_, view) = shard.get("lm_head.weight_scale_2").unwrap();
        assert!(std::ptr::eq(view, &data[data.len() - 4..]));
        assert_eq!(view, bytes);
        for broken in ["[1,5]", "[0,3]", "[0,4.0]", "[4,0]", "[0,18446744073709551616]"] {
            assert!(Shard::parse(&file(&entry.replace("[0,4]", broken))).is_err());
        }
        assert!(Shard::parse(&file(&format!("{entry},{entry}"))).is_err());
        assert!(Shard::parse(&file(&entry.replace("F32", "F16"))).is_err());
        assert!(Shard::parse(&data[..data.len() - 1]).is_err());
        assert!(Shard::parse(&[data.as_slice(), &[0]].concat()).is_err());
    }
}
