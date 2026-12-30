// SPDX-License-Identifier: Apache-2.0
use crate::Share;
use doors::head::NanoSift;
use layers::codes::{Bits, encode, encode_in_order};
use model::{Lay, Spot};
use pack::Pack;
use std::fs::{self, File};
use std::io::{self, Read};
use std::os::unix::fs::FileExt;
use std::path::Path;

const REDUCED: usize = 768;
const FULL: usize = 3072;
/// A card's quarter of the vocabulary.
const WORDS: usize = 65536;
const PROJECTION: usize = REDUCED * FULL * 2;
const TABLE: usize = WORDS * REDUCED * 2;

/// How a card finds the best of its words.
pub(crate) enum Words {
    /// It multiplies every one in full.
    Full,
    /// There is room for the codes, and `bind` brings them.
    Planned(Coded),
    /// Codes say which words cannot win: `head_nano_sift`.
    Coded(Coded),
}

#[derive(Clone, Copy)]
pub(crate) struct Coded {
    pub codes: Spot,
    pub scales: Spot,
    /// What the cards tell each other of a row's best words.
    pub post: Spot,
}

impl Coded {
    /// So many rows are looked for in one launch.
    pub const ROWS: i32 = 16;

    pub fn new(lay: &mut Lay) -> Self {
        Self {
            codes: lay.fit(NanoSift::codes_bytes()),
            scales: lay.fit(NanoSift::scales_bytes()),
            post: lay.fit(NanoSift::post0_bytes()),
        }
    }

    /// The card's word in a place of the codes, as in `kernels/head/nano_sift.cu`: words beside each other are far apart there.
    fn word_at(place: usize) -> usize {
        place * 40503 % WORDS
    }
}

/// How the drafter finds its words.
pub(crate) enum Proposal {
    /// As the target does.
    Full,
    Planned(Reduced),
    /// By the codes of a basis that was fitted to its rows: `head_guess`.
    Reduced(Reduced),
}

#[derive(Clone, Copy)]
pub(crate) struct Reduced {
    pub projection: Spot,
    pub codes: Spot,
    pub scales: Spot,
}

impl Reduced {
    /// `head_guess` leaves so many offers of a row.
    pub const OFFERS: i32 = 128;

    pub fn new(lay: &mut Lay) -> Self {
        Self {
            projection: lay.take(PROJECTION as u64),
            codes: lay.take(Bits::Four.bytes(WORDS, REDUCED) as u64),
            scales: lay.take(WORDS as u64 * 8),
        }
    }
}

// The MHD1 shard carries the first vocabulary row from the model used
// to train it. A different output head must never get this projection.
fn load(path: &Path, rank: usize, first: &[u8]) -> io::Result<(Vec<u8>, Vec<u8>)> {
    let mut file = File::open(path)?;
    let length = 16 + PROJECTION + 2 * FULL + TABLE;
    if file.metadata()?.len() != length as u64 {
        return Err(io::Error::other("wrong MHD1 length"));
    }
    let mut header = [0u8; 16];
    file.read_exact(&mut header)?;
    let fields = header.as_chunks::<4>().0;
    if fields
        != [
            *b"MHD1",
            (rank as u32).to_le_bytes(),
            (REDUCED as u32).to_le_bytes(),
            (FULL as u32).to_le_bytes(),
        ]
    {
        return Err(io::Error::other("wrong MHD1 rank, version or dimensions"));
    }
    let mut projection = vec![0; PROJECTION];
    file.read_exact(&mut projection)?;
    let mut marker = [0; FULL * 2];
    file.read_exact(&mut marker)?;
    if marker != first {
        return Err(io::Error::other("MHD1 and output.weight disagree"));
    }
    let mut table = vec![0; TABLE];
    file.read_exact(&mut table)?;
    if projection.as_chunks::<2>().0.iter().any(|pair| pair[1] & 0x7c == 0x7c) {
        return Err(io::Error::other("non-finite MHD1 weight"));
    }
    Ok((projection, table))
}

impl Share {
    /// Reads the head once more from the pack and lays its codes out for the card, and those of the drafter's basis if the pack has one.
    pub(crate) fn bind_head(&mut self, folder: &Path) -> Result<(), String> {
        let coded = match self.words {
            Words::Full => return Ok(()),
            Words::Planned(coded) => coded,
            Words::Coded(_) => return Err("Nano's head is bound already".into()),
        };
        let rank = self.rank.index();
        let file = folder.join(format!("rank{rank}.hpk"));
        let pack = Pack::open(&file).map_err(|e| format!("{}: {e}", file.display()))?;
        let head = self.weights["output.weight"];
        let mut matrix = vec![0; head.bytes as usize];
        File::open(&file)
            .and_then(|f| f.read_exact_at(&mut matrix, pack.data_offset() as u64 + head.at))
            .map_err(|e| format!("{}: {e}", file.display()))?;
        let made = encode_in_order(&matrix, FULL, Bits::Six, Coded::word_at).map_err(|e| format!("{}: {e}", file.display()))?;
        self.plan.fixed.extend([(coded.codes, made.codes), (coded.scales, made.scales)]);
        self.words = Words::Coded(coded);

        let Some(draft) = &mut self.draft else { return Ok(()) };
        let Proposal::Planned(reduced) = draft.head else { return Ok(()) };
        let dir = folder.join("m768");
        match fs::symlink_metadata(&dir) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                draft.head = Proposal::Full;
                return Ok(());
            }
            Err(e) => return Err(format!("{}: {e}", dir.display())),
            Ok(_) => {}
        }
        let shard = dir.join(format!("rank{rank}.bin"));
        let (projection, table) = load(&shard, rank, &matrix[..2 * FULL]).map_err(|e| format!("{}: {e}", shard.display()))?;
        let made = encode(&table, REDUCED, Bits::Four).map_err(|e| format!("{}: {e}", shard.display()))?;
        self.plan.fixed.extend([(reduced.projection, projection), (reduced.codes, made.codes), (reduced.scales, made.scales)]);
        draft.head = Proposal::Reduced(reduced);
        Ok(())
    }
}

#[cfg(all(test, feature = "registered"))]
mod tests {
    use crate::Nano;
    use model::{Family, Part, Step, Wishes};
    use pack::Pack;
    use std::path::PathBuf;
    use units::{Pos, Rows};

    #[test]
    fn proposal_heads() -> Result<(), String> {
        let dir = PathBuf::from(std::env::var_os("NANO_PACK").expect("set NANO_PACK to the four Nano HPKs"));
        let packs = (0..4)
            .map(|i| Pack::open(dir.join(format!("rank{i}.hpk"))).unwrap())
            .collect::<Vec<_>>();
        let model = Nano::read(&packs.iter().map(Pack::head).collect::<Vec<_>>())?;
        let wishes = Wishes {
            drafts: Some(Rows(3)),
            longest: Some(Pos(4096)),
            chats: Some(24),
            ..Default::default()
        };
        let projected = dir.join("m768").try_exists().unwrap();
        if projected {
            use std::os::unix::fs::FileExt;
            let weight = packs[0]
                .head()
                .tensors
                .iter()
                .find(|w| w.name == "output.weight")
                .unwrap();
            let mut first = [0; 2 * super::FULL];
            std::fs::File::open(dir.join("rank0.hpk"))
                .unwrap()
                .read_exact_at(&mut first, (packs[0].data_offset() + weight.offset) as u64)
                .unwrap();
            let shard = dir.join("m768/rank0.bin");
            assert!(super::load(&shard, 1, &first).unwrap_err().to_string().contains("rank"));
            first[0] ^= 1;
            assert!(
                super::load(&shard, 0, &first)
                    .unwrap_err()
                    .to_string()
                    .contains("disagree")
            );
        }
        for mut part in model.fit(32 << 30, &wishes)?.parts {
            part.bind(&dir)?;
            for n in [1, 4, 8, 24] {
                let shape = crate::Shape {
                    rows: n * 4,
                    groups: n,
                    asks: n * 4,
                    prefix: None,
                    guesses: 3,
                    search: crate::slot::Search::Full,
                    choices: vec![],
                };
                let steps = part.steps(&shape);
                part.plan().audit(&steps)?;
                let calls = |name: &str| {
                    steps
                        .iter()
                        .filter(|step| matches!(step, Step::Run(launch) if launch.name() == name))
                        .count()
                };
                assert_eq!(calls("head_guess"), if projected { 3 } else { 0 });
                let searches = if projected { 1 } else { 4 };
                // The words of all four rows of a chain, then for each guess without a head of its own one row.
                assert_eq!(calls("head_nano_sift"), (n as usize * 4).div_ceil(16) + (searches - 1) * (n as usize).div_ceil(16));
                assert_eq!(calls("head_shortlist"), 0);
                assert_eq!(calls("head_winner"), 4 - searches);
                assert_eq!(calls("attention_index_keys"), 8);
                // 24 chains of four already run through the separate TP4 prompt search.
                assert_eq!(calls("attention_sparse_mqa"), if n == 24 { 0 } else { 8 });
                assert_eq!(calls("attention_nano_read"), if n == 24 { 8 } else { 0 });
                assert_eq!(calls("draft_nano_keys"), 4);
                assert_eq!(calls("draft_nano_search"), 3);
            }
        }
        Ok(())
    }
}
