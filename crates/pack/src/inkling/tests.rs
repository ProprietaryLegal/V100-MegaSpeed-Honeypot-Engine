// SPDX-License-Identifier: Apache-2.0
use super::*;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::PathBuf;

pub(super) fn input(key: &str) -> PathBuf {
    std::env::var_os(key).unwrap_or_else(|| panic!("set {key}")).into()
}

/// Check all the other fields without reading 330 GB of experts. Exercise
/// the ordinary HPK writer, checksums and reader one rank at a time.
#[test]
#[ignore = "needs V-12, the NVFP4 checkpoint and a scratch directory"]
fn public_nonexpert_ranks() -> Result<()> {
    let root = input("INKLING_CHECKPOINT");
    let base = input("INKLING_BASE");
    let scratch = input("INKLING_SCRATCH");
    let main = source(&root)?;
    let draft = Checkpoint::open(root.join("mtp.safetensors"))?;
    let calibration = Calibration::open(&input("INKLING_CALIBRATED"))?;
    let mut ranks = plans(&main, &calibration)?;
    let workers = std::thread::available_parallelism()?.get().min(8);
    ends::append(&mut ranks, &main.checkpoint, &draft, workers)?;
    let mut total = 0;
    for (k, mut plan) in ranks.into_iter().enumerate() {
        let (s, r) = (k / TP, k % TP);
        for mut piece in std::mem::take(&mut plan.pieces) {
            let w = piece.weight;
            if !w.name.contains(".experts.") {
                piece.weight = plan.next(w.name, w.layout, w.shape)?;
                plan.pieces.push(piece);
            }
        }
        let path = scratch.join(format!("nonexpert-{}-{k}.test", std::process::id()));
        crate::write::write_rank(plan, CONFIG, &path, workers, crate::Crc32c::new()?)?;
        let pack = crate::Pack::open(&path)?;
        assert_eq!(pack.head().rank.index(), k);
        assert_eq!(pack.head().rank.count(), 12);
        let mut count = 0;
        let mut compare = |prefix: &str, reference: &Checkpoint| -> Result<()> {
            for (field, tensor) in reference.iter() {
                let name = format!("{prefix}.{field}");
                assert_eq!(pack.head().weight(&name)?.shape, tensor.extent.shape);
                let got = pack.weight(&name)?;
                let mut expected = vec![0; tensor.extent.bytes];
                tensor.read_at(0, &mut expected)?;
                assert_eq!(got.len(), expected.len(), "{k} {name}");
                if let Some(i) = got.iter().zip(&expected).position(|(x, y)| x != y) {
                    panic!("rank {k} {name} byte {i}: got {}, expected {}", got[i], expected[i]);
                }
                count += 1;
                total += expected.len();
            }
            Ok(())
        };
        for layer in [0..17, 17..33, 33..48][s].clone() {
            compare(
                &format!("layers.{layer}"),
                &calibration.files[&format!("L{layer:02}r{r}.dense")],
            )?;
        }
        if s != 1 {
            compare("embed", &Checkpoint::shard(&base.join(format!("embed.r{r}")))?)?;
        }
        if s == 2 {
            for group in ["draft", "head"] {
                compare(group, &Checkpoint::shard(&base.join(format!("{group}.r{r}")))?)?;
            }
            compare("rank", &calibration.files[&format!("rank.r{r}")])?;
        }
        assert_eq!(count, pack.head().tensors.len());
        fs::remove_file(path)?;
        eprintln!("rank {k} matched {count} nonexpert fields, {total} bytes so far");
    }
    Ok(())
}

#[test]
#[ignore = "needs the published NVFP4 checkpoint and V-12 files"]
fn public_experts() -> Result<()> {
    let root = input("INKLING_CHECKPOINT");
    let base = input("INKLING_BASE");
    let calibration = input("INKLING_CALIBRATED");
    let src = source(&root)?;
    assert!(Checkpoint::open(root.join("model.safetensors.index.json")).is_err());
    let offsets = [0, 1_019_215_872, 1_146_617_856, 1_656_225_792];
    let lengths = [2_654_208, 331_776, 1_327_104, 165_888];
    let mut scratch = Vec::new();
    for (layer, r, e) in [(0, 0, 0), (5, 1, 97), (17, 2, 191), (47, 3, 383)] {
        let prefix = format!("L{layer:02}r{r}");
        let original = File::open(base.join(format!("{prefix}.experts")))?;
        let weights = Checkpoint::shard(&calibration.join(format!("{prefix}.dense")))?;
        let rank = Checkpoint::shard(&calibration.join(format!("rank.r{r}")))?;
        let mut plan = Plan::new(FAMILY, Default::default(), Rank::new(r, CARDS)?);
        experts::append(&mut plan, &src.checkpoint, layer)?;
        assert_eq!(plan.end(), 1_719_926_784);
        dense(&mut plan, &weights, layer)?;
        ranking(&mut plan, &rank)?;
        let mut fields = Vec::new();
        for (i, piece) in plan.pieces[..4].iter().enumerate() {
            let at = lengths[i] * e;
            let mut expected = vec![0; lengths[i]];
            original.read_exact_at(&mut expected, (offsets[i] + at) as u64)?;
            let mut got = vec![0; lengths[i]];
            // Split inside a code word and a panel, and cross an expert boundary.
            let (head, tail) = got.split_at_mut(4093);
            piece.fill(at, head, &mut scratch)?;
            piece.fill(at + head.len(), tail, &mut scratch)?;
            assert!(got == expected, "{prefix} expert {e} block {i}");
            let mut cross = [0; 513];
            let start = lengths[i] * e.max(1) - 127;
            piece.fill(start, &mut cross, &mut scratch)?;
            let mut want = [0; 513];
            original.read_exact_at(&mut want, (offsets[i] + start) as u64)?;
            assert_eq!(cross, want);
            fields.push(got);
        }
        let mut prepared = vec![0; EXPERT_BYTES];
        let expert = Expert {
            code13: &fields[0],
            scale13: &fields[1],
            code2: &fields[2],
            scale2: &fields[3],
        };
        expert.prepare(&mut prepared)?;
        if let Some(directory) = std::env::var_os("INKLING_PREPARED") {
            std::fs::write(Path::new(&directory).join(format!("{prefix}.{e}")), prepared)?;
        }
        let mut bad = fields[1].clone();
        bad[1] = 0x7f;
        assert!(
            Expert { scale13: &bad, ..expert }
                .prepare(&mut vec![0; EXPERT_BYTES])
                .is_err()
        );
    }
    Ok(())
}
