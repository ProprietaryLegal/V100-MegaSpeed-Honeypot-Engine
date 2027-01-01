// SPDX-License-Identifier: Apache-2.0
use pack::safetensors::Checkpoint;
use pack::{BLOCK, PAGE, Pack, aligned};
use std::io::{self, Result};
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

fn threads(s: &str) -> Result<usize> {
    let available = std::thread::available_parallelism()?.get();
    s.parse::<usize>().ok().filter(|&n| n > 0 && n <= available).ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidInput, "expected a positive thread count within available processors")
    })
}

fn run(args: &[String]) -> Result<()> {
    match args {
        [command, source, output] if command == "nano-rows" => {
            pack::nano::pack_rows(Path::new(source), Path::new(output))
        }
        [command, source, output, cards, first, workers] if command == "ranks" => {
            let number = |s: &String| s.parse::<usize>().map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e));
            let heads = pack::pack_ranks(Path::new(source), Path::new(output), number(cards)?, number(first)?, threads(workers)?)?;
            for head in &heads {
                println!("{output}/rank{}.hpk {} weights, {} data bytes", head.rank.index(), head.tensors.len(), head.data_bytes);
            }
            Ok(())
        }
        [command, source, output, cards, workers, rest @ ..] if command == "build" => {
            if let [flag, banks, natives @ ..] = rest
                && flag == "--exl3"
                && natives.len() <= 1
            {
                let started = Instant::now();
                let cards = cards.parse::<usize>().map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
                let natives = natives.first().map(Path::new);
                told(output, started, &pack::deepseek::pack_exl3(Path::new(source), Path::new(banks), natives, Path::new(output), cards, threads(workers)?)?);
                return Ok(());
            }
            let (build, draft): (Builder, _) = match rest {
                [flag, folder] if flag == "--inkling" => (pack::inkling::pack, std::slice::from_ref(folder)),
                [draft @ .., option] if option == "--pictures" => (pack::pack_with_pictures, draft),
                [draft @ .., option] if option == "--qwen-dual" => (pack::qwen4::pack_dual, draft),
                [draft @ .., option] if option == "--qwen-panels" => (pack::qwen4::pack_panels, draft),
                draft => (pack::pack_checkpoint, draft),
            };
            if draft.len() > 1 || draft.iter().any(|s| s.starts_with("--")) {
                return Err(io::Error::new(io::ErrorKind::InvalidInput, "expected [DRAFTER] [--pictures | --qwen-panels | --qwen-dual], or --exl3 BANKS [NATIVE_LIST]"));
            }
            let started = Instant::now();
            let cards = cards.parse::<usize>().map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
            let heads = build(
                Path::new(source),
                draft.first().map(Path::new),
                Path::new(output),
                cards,
                threads(workers)?,
            )?;
            told(output, started, &heads);
            Ok(())
        }
        [command, source, pack, workers] if command == "pictures" => {
            let folder = Path::new(pack);
            let write = match Pack::open(folder.join("rank0.hpk"))?.head().family.as_str() {
                pack::qwen4::FAMILY => pack::qwen4_eyes::write,
                pack::deepseek::FAMILY => pack::deepseek_eyes::write,
                other => return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("no separate picture file for {other}"))),
            };
            let head = write(Path::new(source), folder, threads(workers)?)?;
            println!("{pack}/pictures.hpk {} weights, {} data bytes", head.tensors.len(), head.data_bytes);
            Ok(())
        }
        [command, source] if command == "list" => {
            let checkpoint = Checkpoint::open(source)?;
            let mut entries = json::Object::default();
            for (name, tensor) in checkpoint.iter() {
                let e = tensor.extent;
                entries.set(
                    name,
                    json::object! {
                        "file" => tensor.shard, "dtype" => e.dtype.name(),
                        "shape" => e.shape.clone(), "offset" => e.offset, "bytes" => e.bytes,
                    },
                );
            }
            println!("{}", json::Value::Object(entries));
            Ok(())
        }
        [command, path] if command == "head" => {
            println!("{}", Pack::open(path)?.head().json());
            Ok(())
        }
        [command, path, workers] if command == "check" => {
            let count = threads(workers)?;
            let pack = Pack::open(path)?;
            let mut storage = (0..3 * count).map(|_| vec![0; BLOCK + PAGE - 1]).collect::<Vec<_>>();
            let mut buffers = storage.iter_mut().map(|b| aligned(b, BLOCK)).collect::<Result<Vec<_>>>()?;
            let started = Instant::now();
            let mut bytes = 0;
            pack.with_blocks(count, &mut buffers, |blocks| {
                for result in blocks {
                    let block = result?;
                    if block.offset != bytes {
                        return Err(io::Error::other("non-contiguous load"));
                    }
                    bytes += block.bytes().len();
                }
                Ok(())
            })?;
            if bytes != pack.head().data_bytes {
                return Err(io::Error::other("incomplete load"));
            }
            let elapsed = started.elapsed().as_secs_f64();
            pack.check_scales(count)?;
            pack.check_bases(count)?;
            println!("{path} {bytes} bytes with CRC-32C in {elapsed:.3} s, {:.3} GB/s", bytes as f64 / elapsed / 1e9);
            Ok(())
        }
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "usage: pack build CHECKPOINT NEW_DIR CARDS THREADS [DRAFTER] [--pictures | --qwen-panels | --qwen-dual] | build CHECKPOINT NEW_DIR 12 THREADS --inkling CALIBRATED | ranks CHECKPOINT NEW_DIR CARDS FIRST THREADS | pictures CHECKPOINT PACK THREADS (DeepSeek or Qwen4, one file beside its cards) | nano-rows TP4 NEW_DIR | list CHECKPOINT | head FILE | check FILE THREADS",
        )),
    }
}

/// What a build has written.
fn told(output: &str, started: Instant, heads: &[pack::Head]) {
    for head in heads {
        println!("{output}/rank{}.hpk {} weights, {} data bytes, {} blocks", head.rank.index(), head.tensors.len(), head.data_bytes, head.crc32c.len());
    }
    let unit = if heads.len() == 1 { "card" } else { "cards" };
    println!("{} {unit} in {:.3} s, source {}", heads.len(), started.elapsed().as_secs_f64(), heads[0].fingerprint);
}

type Builder = fn(&Path, Option<&Path>, &Path, usize, usize) -> Result<Vec<pack::Head>>;

fn main() -> ExitCode {
    match run(&std::env::args().skip(1).collect::<Vec<_>>()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("pack: {error}");
            ExitCode::FAILURE
        }
    }
}
