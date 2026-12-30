// SPDX-License-Identifier: Apache-2.0
use crate::fingerprint::fingerprint;
use crate::format::{MAGIC, PREFIX, VERSION, head_bytes};
use crate::load::DIRECT;
use crate::plan::{Plan, Source};
use crate::{BLOCK, Crc32c, Head, PAGE, Rank, STEP, aligned, bases, invalid, scales, wrong};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Result, Write};
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

// Each job owns a disjoint block. Return results in file order, regardless of
// the order in which the drive finishes. Stop issuing work on the first fault.
pub(crate) fn parallel<S: Default, T: Send>(
    workers: usize,
    jobs: usize,
    run: impl Fn(usize, &mut S) -> Result<T> + Sync,
) -> Result<Vec<T>> {
    let next = AtomicUsize::new(0);
    let mut results = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for _ in 0..workers.min(jobs) {
            handles.push(scope.spawn(|| {
                let mut scratch = S::default();
                let mut done = Vec::new();
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= jobs {
                        return Ok(done);
                    }
                    match run(i, &mut scratch) {
                        Ok(t) => done.push((i, t)),
                        Err(e) => {
                            next.store(jobs, Ordering::Relaxed);
                            return Err(e);
                        }
                    }
                }
            }));
        }
        let mut items = Vec::with_capacity(jobs);
        for h in handles {
            items.extend(h.join().expect("pack worker panicked")?);
        }
        Ok::<_, io::Error>(items)
    })?;
    results.sort_unstable_by_key(|&(i, _)| i);
    Ok(results.into_iter().map(|(_, t)| t).collect())
}

fn write_at(file: &File, offset: usize, data: &[u8]) -> Result<()> {
    let sent = file.write_at(data, offset as u64)?;
    if sent != data.len() {
        return Err(io::Error::new(io::ErrorKind::WriteZero, format!("wrote {sent} of {} at {offset}", data.len())));
    }
    Ok(())
}

#[derive(Default)]
struct Workspace {
    output: Vec<u8>,
    panel: Vec<u8>,
}

pub(crate) fn write_rank(plan: Plan<'_>, fingerprint: &str, path: &Path, threads: usize, crc: Crc32c) -> Result<Head> {
    let data_bytes = plan.end().checked_next_multiple_of(STEP).ok_or_else(|| invalid("image size overflows"))?;
    let blocks = data_bytes.div_ceil(BLOCK);
    let mut head = Head {
        family: plan.family.into(),
        sizes: plan.sizes,
        rank: plan.rank,
        drafter: plan.drafter,
        pictures: plan.pictures,
        tokenizer: if plan.family == crate::nano::FAMILY { "tekken.json" } else { "tokenizer.json" }.into(),
        chat_form: if plan.family == crate::nano::FAMILY { "tekken.json" } else { "chat_template.jinja" }.into(),
        fingerprint: fingerprint.into(),
        data_bytes,
        crc32c: vec![u32::MAX; blocks],
        tensors: plan.pieces.iter().map(|p| p.weight.clone()).collect(),
    };
    head.validate()?;
    // Reserve the longest decimal checksum table. The data positions are
    // fixed before the first write, even if a table crosses a 2 MiB boundary.
    let capacity = head.json().to_string().len();
    let start = head_bytes(capacity)?;
    let file = OpenOptions::new().write(true).create_new(true).custom_flags(DIRECT).open(path)?;
    file.set_len((start + data_bytes) as u64)?;
    let pieces = plan.pieces;
    head.crc32c = parallel(threads, blocks, |index, work: &mut Workspace| {
        let begin = index * BLOCK;
        let end = (begin + BLOCK).min(data_bytes);
        work.output.resize(BLOCK + PAGE - 1, 0);
        let out = aligned(&mut work.output, end - begin)?;
        out.fill(0);
        let first = pieces.partition_point(|p| p.weight.offset + p.weight.bytes <= begin);
        for piece in pieces[first..].iter().take_while(|p| p.weight.offset < end) {
            let t = &piece.weight;
            let from = t.offset.max(begin);
            let to = (t.offset + t.bytes).min(end);
            piece
                .fill(from - t.offset, &mut out[from - begin..to - begin], &mut work.panel)
                .map_err(|e| io::Error::new(e.kind(), format!("{} block {index}: {e}", t.name)))?;
            if scales::binds(plan.family, t) {
                let codes = pieces.iter().find(|p| t.name.strip_suffix("_scale") == Some(&p.weight.name)).expect("the head pairs them");
                scales::check(&t.name, from - t.offset, &out[from - begin..to - begin], |group, bytes| {
                    codes.fill(8 * group, bytes, &mut work.panel)
                })?;
            }
        }
        let sum = crc.checksum(out);
        write_at(&file, start + begin, out)?;
        Ok(sum)
    })?;
    let mut raw = vec![0u8; start + PAGE - 1];
    let buf = aligned(&mut raw, start)?;
    let json = head.json().to_string();
    buf[..8].copy_from_slice(MAGIC);
    buf[8..12].copy_from_slice(&VERSION.to_le_bytes());
    buf[12..16].copy_from_slice(&(capacity as u32).to_le_bytes());
    let payload = &mut buf[PREFIX..PREFIX + capacity];
    payload[..json.len()].copy_from_slice(json.as_bytes());
    payload[json.len()..].fill(b' ');
    let checksum = crc.checksum(payload);
    buf[16..20].copy_from_slice(&checksum.to_le_bytes());
    write_at(&file, 0, buf)?;
    file.sync_all()?;
    Ok(head)
}

/// Write one self-contained weight file per rank into a new directory. No
/// existing pack is replaced. The same assets are shared by all rank heads.
pub fn pack_checkpoint(source: &Path, drafter: Option<&Path>, output: &Path, cards: usize, workers: usize) -> Result<Vec<Head>> {
    build(source, drafter, output, cards, workers, false)
}

/// The ranks of a DeepSeek pack from `first` on, for a pack that lies on two drives or was cut short. The heads are those of a whole run; the host's
/// shards lie with the first rank only.
pub fn pack_ranks(source: &Path, output: &Path, cards: usize, first: usize, workers: usize) -> Result<Vec<Head>> {
    Rank::new(first, cards)?;
    let main = Source::open(source)?;
    let family = main.config.at("config").field("model_type").and_then(|v| v.text()).map_err(wrong)?;
    if family != crate::deepseek::FAMILY {
        return Err(invalid(format!("a part of a pack: only for DeepSeek, not {family:?}")));
    }
    crate::deepseek::build(&main, None, (source, output), first..cards, workers)
}

pub(crate) fn build(
    source: &Path,
    drafter: Option<&Path>,
    output: &Path,
    cards: usize,
    workers: usize,
    pictures: bool,
) -> Result<Vec<Head>> {
    if workers == 0 || workers > std::thread::available_parallelism()?.get() {
        return Err(invalid("thread count outside available processors"));
    }
    Rank::new(0, cards)?;
    if output.try_exists()? {
        return Err(io::Error::new(io::ErrorKind::AlreadyExists, format!("{} exists", output.display())));
    }
    if source.join("params.json").try_exists()? && source.join("tekken.json").try_exists()? {
        if pictures || drafter.is_some() || source.join("config.json").try_exists()? {
            return Err(invalid("expected only Nano params, Tekken and the built-in drafter"));
        }
        return crate::nano::build(source, output, cards, workers);
    }
    let mut main = Source::open(source)?;
    let mut draft = drafter.map(Source::open).transpose()?;
    let family = main.config.at("config").field("model_type").and_then(|v| v.text()).map_err(wrong)?.to_owned();
    let describe = match family.as_str() {
        crate::deepseek::FAMILY if !pictures => {
            return crate::deepseek::build(&main, draft.as_ref(), (source, output), 0..cards, workers);
        }
        crate::muse::FAMILY => {
            for source in std::iter::once(&mut main).chain(&mut draft) {
                source.bases = bases::all(&source.checkpoint, workers)?;
            }
            crate::muse::describe
        }
        crate::qwen4::FAMILY if !pictures => {
            return crate::qwen4::build(&main, draft.as_ref(), (source, output), cards, workers, crate::qwen4::Form::Rows);
        }
        _ => return Err(invalid(format!("unsupported family {family:?}"))),
    };
    let mut plans = Vec::new();
    for index in 0..cards {
        let mut plan = describe(&main, draft.as_ref(), Rank::new(index, cards)?)?;
        if pictures {
            crate::muse_eyes::append(&main, &mut plan)?;
        }
        plans.push(plan);
    }
    let mut assets = Vec::new();
    for name in ["tokenizer.json", "chat_template.jinja", "tokenizer_config.json", "generation_config.json"] {
        let data = fs::read(source.join(name)).map_err(|e| io::Error::new(e.kind(), format!("{name}: {e}")))?;
        if data.is_empty() {
            return Err(invalid(format!("empty {name}")));
        }
        assets.push((name, data));
    }
    let fingerprint = fingerprint(&main, draft.as_ref(), &assets, workers)?;
    finish(output, plans, assets, fingerprint, workers, |_, _, _| Ok(()))
}

/// Publish the ranks only after the family's host files and their checksums are ready.
pub(crate) fn finish(
    output: &Path,
    mut plans: Vec<Plan<'_>>,
    assets: Vec<(&str, Vec<u8>)>,
    fingerprint: String,
    workers: usize,
    host: impl FnOnce(&Path, Crc32c, &mut [Plan<'_>]) -> Result<()>,
) -> Result<Vec<Head>> {
    let ranks: Vec<_> = plans.iter().map(|plan| plan.rank.index()).collect();
    let crc = Crc32c::new()?;
    fs::create_dir(output)?;
    for (name, data) in assets {
        let mut file = File::create_new(output.join(name))?;
        file.write_all(&data)?;
        file.sync_all()?;
    }
    host(output, crc, &mut plans)?;
    let mut heads = Vec::new();
    for plan in plans {
        let rank = plan.rank.index();
        let partial = output.join(format!("rank{rank}.partial"));
        let head =
            write_rank(plan, &fingerprint, &partial, workers, crc).map_err(|e| io::Error::new(e.kind(), format!("card {rank}: {e}")))?;
        heads.push(head);
    }
    for rank in ranks {
        fs::rename(output.join(format!("rank{rank}.partial")), output.join(format!("rank{rank}.hpk")))?;
    }
    File::open(output)?.sync_all()?;
    Ok(heads)
}
