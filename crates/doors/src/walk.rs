// SPDX-License-Identifier: Apache-2.0
//! Walks: launches that follow each other, done by one program whose blocks stay on the card (`kernels/round/list.h`). The library says which it can join.

use crate::letter::Letter;
use crate::made::{self, Launch, attention, draft, experts, head, links, multiply, norm, round, state};
use crate::parts::*;
use std::ffi::c_void;

/// Every library, opened, and what the kind `round` has for the host.
pub struct Kernels {
    doors: made::Kernels,
    list: List,
    qwen_list: List,
    nano_list: List,
    layers_list: List,
    pub(crate) letter: Letter,
    pub(crate) why: Why,
}

type List = unsafe extern "C" fn(*const One, i32, *mut c_void, i32) -> Taken;

// Each builder numbers its own doors from one. Only the local tag
// crosses the ABI, so builders cannot read another family's structs.
const QWEN: i32 = 256;
const NANO: i32 = 512;
/// Half layers of a written round of Qwen4 over four cards, which go by letters.
const LAYERS: i32 = 768;

/// A walk through Nano's layers takes so many rows at most.
pub const NANO_ROWS: i32 = 32;
/// What it has of a row at `experts::Latent::mid`: the middle values of its ten experts, and behind those of all rows the sums of the experts in FP32.
pub const NANO_MID: u64 = 10 * (1024 * 2 + 768 * 4);
/// The same at `attention::SparseMqa::scores`: eight branches of four heads, each 256 sums, its best score and the sum of its weights. Of fewer than eight rows a walk has as much as of eight.
/// The single launches need less of both.
pub const NANO_SCORES: u64 = 4 * 8 * (256 + 2) * 4;

/// The drafter's walk has the rows of a round and those that guess, one a chat, beside each other: so many at most.
const NANO_BOTH: u64 = NANO_ROWS as u64 + 24;

/// Whether these rooms have space for all of them, with so many bytes each. Where a pass has fewer rows than that the drafter goes on launch by launch.
fn for_both(rooms: &[(Spot, u64)]) -> bool {
    rooms.iter().all(|(room, each)| room.bytes >= NANO_BOTH * each)
}

/// Whether a room holds what a walk has there. One that does not is a mistake in the plan: the walk would write behind it.
fn roomy(name: &str, spot: Spot, rows: i32, each: u64) -> Done {
    spot.takes(name, times(whole(rows), Some(each)), 16).map_err(|what| refused("round_nano_list", what))
}

/// `round_launch_t`
#[repr(C)]
struct One {
    kind: i32,
    door: *const c_void,
}

/// `round_list_t`
#[repr(C)]
struct Taken {
    launches: i32,
    steps: i32,
    heads: i32,
    cards: i32,
    several: i32,
    rows: i32,
}

/// `ROUND_STEP_BYTES`, in words of the alignment that the card wants.
type StepBytes = [u128; 12];

/// What stands in a row of launches once those that follow each other are joined.
pub enum Piece {
    /// One as it was, by its place in the row.
    Launch(usize),
    Walk(Joined),
}

/// The first launches of a row that one walk does.
pub struct Joined {
    pub launches: usize,
    pub steps: i32,
    program: Program,
    /// What the card must have at `Walk::list`.
    pub list: Vec<u8>,
}

enum Program {
    Muse { heads: i32, cards: i32, several: i32, rows: i32 },
    Qwen,
    QwenCards { cards: i32 },
    Nano { rows: i32 },
    NanoDraft { rows: i32 },
    QwenLayers { second: i32, rows: i32 },
    QwenLayersOne { second: i32, rows: i32 },
    QwenLayersTwelveOne { second: i32, rows: i32 },
}

impl Joined {
    pub fn launch(&self, list: Spot, counts: Spot) -> Launch {
        let steps = self.steps;
        match self.program {
            Program::Muse { heads, cards, several, rows } => Launch::RoundWalk(round::Walk { steps, heads, cards, several, rows, list, counts }),
            Program::QwenCards { cards } => Launch::RoundQwenCards(round::QwenCards { steps, cards, list, counts }),
            Program::Qwen => Launch::RoundQwen(round::Qwen { steps, list, counts }),
            Program::Nano { rows } => Launch::RoundNano(round::Nano { steps, rows, list, counts }),
            Program::NanoDraft { rows } => Launch::RoundNanoDraft(round::NanoDraft { steps, rows, list, counts }),
            Program::QwenLayers { second, rows } => Launch::RoundQwenLayers(round::QwenLayers { steps, second, rows, list, counts }),
            Program::QwenLayersOne { second, rows } => Launch::RoundQwenLayersOne(round::QwenLayersOne { steps, second, rows, list, counts }),
            Program::QwenLayersTwelveOne { second, rows } => Launch::RoundQwenLayersTwelveOne(round::QwenLayersTwelveOne { steps, second, rows, list, counts }),
        }
    }
}

/// What the library is given for a launch that it knows how to join.
enum Known {
    Split(multiply::RawSplit),
    Plain(multiply::RawPlain),
    Silu(multiply::RawSilu),
    Window(attention::RawRoundWindow),
    All(attention::RawRoundAll),
    Sandwich(norm::RawSandwich),
    Tap(draft::RawTap),
    LinksAttend(links::RawAttend),
    LinksSandwich(links::RawSandwich),
    Windows(attention::RawRoundsWindow),
    Alls(attention::RawRoundsAll),
    LinksInlet(links::RawInlet),
    LinksLook(links::RawLook),
    LinksOutlet(links::RawOutlet),
    TwelveRows(multiply::RawTwelveRows),
    TwelveSplit(multiply::RawTwelveSplit),
    TwelveSilu(multiply::RawTwelveSilu),
    LinksTwelve(links::RawTwelve),
    Eight(attention::RawRoundEight),
    Eights(attention::RawRoundsEight),
    LinksAttendEight(links::RawAttendEight),
    HalfRows(multiply::RawHalfRows),
    Mix(state::RawMix),
    AddMix(state::RawAddMix),
    Delta(state::RawDelta),
    Direct(experts::RawDirect),
    Skinny(experts::RawSkinny),
    Shared(experts::RawShared),
    Inject(state::RawInject),
    Indexed(attention::RawIndexed),
    GreedyHalf(head::RawGreedyHalf),
    Expand(state::RawExpand),
    Lexical(state::RawLexical),
    DeltaProject(state::RawDeltaProject),
    DeltaPart(state::RawDeltaPart),
    IndexedProject(attention::RawIndexedProject),
    IndexedPart(attention::RawIndexedPart),
    QwenOut(links::RawQwenOut),
    QwenMix(state::RawQwenMix),
    QwenRoute(experts::RawQwenRoute),
    QwenSend(experts::RawQwenSend),
    QwenLexical(state::RawQwenLexical),
    QwenBest(links::RawQwenBest),
    NanoProject(multiply::RawHalfRows),
    ReadThree(state::RawReadThree),
    Gdp(state::RawGdp),
    NanoWide(links::RawNanoWide),
    ChooseTen(experts::RawChooseTen),
    Latent(experts::RawLatent),
    NanoLatent(links::RawNanoLatent),
    Squared(experts::RawSquared),
    IndexKeys(attention::RawIndexKeys),
    SparseMqa(attention::RawSparseMqa),
    Prior(draft::RawPrior),
    Table(links::RawTable),
    Rms(norm::RawRms),
    Pair(draft::RawPair),
    DraftKeys(draft::RawNanoKeys),
    Branch(draft::RawBranch),
    DraftSearch(draft::RawNanoSearch),
    Guess(head::RawGuess),
    Tiles(links::RawTiles),
    Winner(head::RawWinner),
    QwenDelta(links::RawQwenDelta),
    QwenIndexed(links::RawQwenIndexed),
    QwenPackedOut(links::RawQwenPackedOut),
    M8(state::RawM8),
    QwenM8(state::RawQwenM8),
    Scan(head::RawScan),
    Pick(links::RawQwenPick),
    States(state::RawQwenDelta),
    Chosen(experts::RawQwenMoe),
    SizedTap(draft::RawSizedTap),
    StatesOne(state::RawQwenDeltaOne),
    ChosenOne(experts::RawQwenMoeOne),
    StatesTwelveOne(state::RawQwenDeltaTwelveOne),
    ChosenTwelveOne(experts::RawQwenMoeTwelveOne),
}

impl Known {
    fn of(launch: &Launch, ground: &Ground) -> Option<Done<Self>> {
        Some(match launch {
            Launch::MultiplySplit(door) => door.raw(ground).map(Known::Split),
            Launch::MultiplyPlain(door) => door.raw(ground).map(Known::Plain),
            Launch::MultiplySilu(door) => door.raw(ground).map(Known::Silu),
            Launch::AttentionRoundWindow(door) => door.raw(ground).map(Known::Window),
            Launch::AttentionRoundEight(door) => door.raw(ground).map(Known::Eight),
            Launch::AttentionRoundsEight(door) => door.raw(ground).map(Known::Eights),
            Launch::LinksAttendEight(door) => door.raw(ground).map(Known::LinksAttendEight),
            Launch::AttentionRoundAll(door) => door.raw(ground).map(Known::All),
            Launch::NormSandwich(door) => door.raw(ground).map(Known::Sandwich),
            Launch::DraftTap(door) => door.raw(ground).map(Known::Tap),
            Launch::LinksAttend(door) => door.raw(ground).map(Known::LinksAttend),
            Launch::LinksSandwich(door) => door.raw(ground).map(Known::LinksSandwich),
            Launch::AttentionRoundsWindow(door) => door.raw(ground).map(Known::Windows),
            Launch::AttentionRoundsAll(door) => door.raw(ground).map(Known::Alls),
            Launch::LinksInlet(door) => door.raw(ground).map(Known::LinksInlet),
            Launch::LinksLook(door) => door.raw(ground).map(Known::LinksLook),
            Launch::LinksOutlet(door) => door.raw(ground).map(Known::LinksOutlet),
            Launch::MultiplyTwelveRows(d) if d.rows <= 16 => d.raw(ground).map(Known::TwelveRows),
            Launch::MultiplyTwelveSplit(d) if d.rows <= 16 => d.raw(ground).map(Known::TwelveSplit),
            Launch::MultiplyTwelveSilu(d) if d.rows <= 16 => d.raw(ground).map(Known::TwelveSilu),
            Launch::LinksTwelve(d) if d.rows <= 16 => d.raw(ground).map(Known::LinksTwelve),
            Launch::MultiplyHalfRows(door) if door.rows <= NANO_ROWS && matches!(door.width, 3072 | 6144) => door.raw(ground).map(Known::NanoProject),
            // The same product by another program, for the rounds that are no walk.
            &Launch::MultiplyNanoPanel(multiply::NanoPanel { rows, width, columns, input, matrix, output }) if rows <= NANO_ROWS => {
                multiply::HalfRows { rows, width, columns, input, matrix, output }.raw(ground).map(Known::NanoProject)
            }
            Launch::StateReadThree(door) if door.rows <= NANO_ROWS => door.raw(ground).map(Known::ReadThree),
            Launch::StateGdp(door) if door.rows <= NANO_ROWS => door.raw(ground).map(Known::Gdp),
            Launch::LinksNanoWide(door) if door.rows <= NANO_ROWS => door.raw(ground).map(Known::NanoWide),
            Launch::ExpertsChooseTen(door) if door.rows <= NANO_ROWS => door.raw(ground).map(Known::ChooseTen),
            Launch::ExpertsLatent(door) if door.rows <= NANO_ROWS => roomy("mid", door.mid, door.rows, NANO_MID).and_then(|()| door.raw(ground)).map(Known::Latent),
            Launch::LinksNanoLatent(door) if door.rows <= NANO_ROWS => door.raw(ground).map(Known::NanoLatent),
            Launch::ExpertsSquared(door) if door.rows <= NANO_ROWS => door.raw(ground).map(Known::Squared),
            Launch::AttentionIndexKeys(door) if door.rows <= NANO_ROWS => door.raw(ground).map(Known::IndexKeys),
            Launch::AttentionSparseMqa(door) if door.rows <= NANO_ROWS => roomy("scores", door.scores, door.rows.max(8), NANO_SCORES).and_then(|()| door.raw(ground)).map(Known::SparseMqa),
            Launch::DraftPrior(door) if door.rows <= NANO_ROWS && for_both(&[(door.places, 4)]) => door.raw(ground).map(Known::Prior),
            Launch::LinksTable(door) if door.rows <= NANO_ROWS && door.width == 3072 => door.raw(ground).map(Known::Table),
            Launch::NormRms(door) if door.rows <= NANO_ROWS && door.width == 3072 && for_both(&[(door.input, 6144)]) => door.raw(ground).map(Known::Rms),
            Launch::DraftPair(door) if door.rows <= NANO_ROWS && for_both(&[(door.joined, 2 * 6144)]) => door.raw(ground).map(Known::Pair),
            Launch::DraftNanoKeys(door) if door.rows <= NANO_ROWS && for_both(&[(door.places, 4), (door.input, 6144), (door.kv, 1024), (door.raw, 264), (door.normalized, 6144)]) => {
                door.raw(ground).map(Known::DraftKeys)
            }
            Launch::DraftBranch(door) if door.rows <= NANO_ROWS => door.raw(ground).map(Known::Branch),
            Launch::DraftNanoSearch(door) if for_both(&[(door.q, 2048)]) => roomy("scores", door.scores, door.rows.max(8), NANO_SCORES).and_then(|()| door.raw(ground)).map(Known::DraftSearch),
            Launch::HeadGuess(door) if door.rows <= NANO_ROWS => roomy("offers", door.offers, door.rows, 160 * 8).and_then(|()| door.raw(ground)).map(Known::Guess),
            Launch::LinksTiles(door) if door.rows <= NANO_ROWS => door.raw(ground).map(Known::Tiles),
            Launch::HeadWinner(door) if door.rows <= NANO_ROWS => door.raw(ground).map(Known::Winner),
            Launch::MultiplyHalfRows(door) => door.raw(ground).map(Known::HalfRows),
            Launch::StateMix(door) => door.raw(ground).map(Known::Mix),
            Launch::StateAddMix(door) => door.raw(ground).map(Known::AddMix),
            Launch::StateDelta(door) => door.raw(ground).map(Known::Delta),
            Launch::ExpertsDirect(door) => door.raw(ground).map(Known::Direct),
            Launch::ExpertsSkinny(door) => door.raw(ground).map(Known::Skinny),
            Launch::ExpertsShared(door) => door.raw(ground).map(Known::Shared),
            Launch::StateInject(door) => door.raw(ground).map(Known::Inject),
            Launch::AttentionIndexed(door) => door.raw(ground).map(Known::Indexed),
            Launch::HeadGreedyHalf(door) => door.raw(ground).map(Known::GreedyHalf),
            Launch::StateExpand(door) => door.raw(ground).map(Known::Expand),
            Launch::StateLexical(door) => door.raw(ground).map(Known::Lexical),
            Launch::StateDeltaProject(door) => door.raw(ground).map(Known::DeltaProject),
            Launch::StateDeltaPart(door) => door.raw(ground).map(Known::DeltaPart),
            Launch::AttentionIndexedProject(door) => door.raw(ground).map(Known::IndexedProject),
            Launch::AttentionIndexedPart(door) => door.raw(ground).map(Known::IndexedPart),
            Launch::LinksQwenOut(door) => door.raw(ground).map(Known::QwenOut),
            Launch::StateQwenMix(door) => door.raw(ground).map(Known::QwenMix),
            Launch::ExpertsQwenRoute(door) => door.raw(ground).map(Known::QwenRoute),
            Launch::ExpertsQwenSend(door) => door.raw(ground).map(Known::QwenSend),
            Launch::StateQwenLexical(door) => door.raw(ground).map(Known::QwenLexical),
            Launch::LinksQwenBest(door) => door.raw(ground).map(Known::QwenBest),
            Launch::LinksQwenDelta(door) => door.raw(ground).map(Known::QwenDelta),
            Launch::LinksQwenIndexed(door) => door.raw(ground).map(Known::QwenIndexed),
            Launch::LinksQwenPackedOut(door) => door.raw(ground).map(Known::QwenPackedOut),
            Launch::StateM8(door) => door.raw(ground).map(Known::M8),
            Launch::HeadScan(door) => door.raw(ground).map(Known::Scan),
            Launch::LinksQwenPick(door) => door.raw(ground).map(Known::Pick),
            Launch::StateQwenM8(door) => door.raw(ground).map(Known::QwenM8),
            Launch::StateQwenDelta(door) => door.raw(ground).map(Known::States),
            Launch::ExpertsQwenMoe(door) => door.raw(ground).map(Known::Chosen),
            Launch::DraftSizedTap(door) => door.raw(ground).map(Known::SizedTap),
            Launch::StateQwenDeltaOne(door) => door.raw(ground).map(Known::StatesOne),
            Launch::ExpertsQwenMoeOne(door) => door.raw(ground).map(Known::ChosenOne),
            Launch::StateQwenDeltaTwelveOne(door) => door.raw(ground).map(Known::StatesTwelveOne),
            Launch::ExpertsQwenMoeTwelveOne(door) => door.raw(ground).map(Known::ChosenTwelveOne),
            _ => return None,
        })
    }

    /// With the number that `round_kind` has for it.
    fn one(&self) -> One {
        let (kind, door) = match self {
            Known::Split(raw) => (1, std::ptr::from_ref(raw).cast()),
            Known::Plain(raw) => (2, std::ptr::from_ref(raw).cast()),
            Known::Silu(raw) => (3, std::ptr::from_ref(raw).cast()),
            Known::Window(raw) => (4, std::ptr::from_ref(raw).cast()),
            Known::All(raw) => (5, std::ptr::from_ref(raw).cast()),
            Known::Sandwich(raw) => (6, std::ptr::from_ref(raw).cast()),
            Known::Tap(raw) => (7, std::ptr::from_ref(raw).cast()),
            Known::LinksAttend(raw) => (8, std::ptr::from_ref(raw).cast()),
            Known::LinksSandwich(raw) => (9, std::ptr::from_ref(raw).cast()),
            Known::Windows(raw) => (10, std::ptr::from_ref(raw).cast()),
            Known::Alls(raw) => (11, std::ptr::from_ref(raw).cast()),
            Known::LinksInlet(raw) => (12, std::ptr::from_ref(raw).cast()),
            Known::LinksLook(raw) => (13, std::ptr::from_ref(raw).cast()),
            Known::LinksOutlet(raw) => (14, std::ptr::from_ref(raw).cast()),
            Known::TwelveRows(raw) => (15, std::ptr::from_ref(raw).cast()),
            Known::TwelveSplit(raw) => (16, std::ptr::from_ref(raw).cast()),
            Known::TwelveSilu(raw) => (17, std::ptr::from_ref(raw).cast()),
            Known::LinksTwelve(raw) => (18, std::ptr::from_ref(raw).cast()),
            Known::Eight(raw) => (19, std::ptr::from_ref(raw).cast()),
            Known::Eights(raw) => (20, std::ptr::from_ref(raw).cast()),
            Known::LinksAttendEight(raw) => (21, std::ptr::from_ref(raw).cast()),
            Known::HalfRows(raw) => (QWEN + 1, std::ptr::from_ref(raw).cast()),
            Known::Mix(raw) => (QWEN + 2, std::ptr::from_ref(raw).cast()),
            Known::AddMix(raw) => (QWEN + 3, std::ptr::from_ref(raw).cast()),
            Known::Delta(raw) => (QWEN + 4, std::ptr::from_ref(raw).cast()),
            Known::Direct(raw) => (QWEN + 5, std::ptr::from_ref(raw).cast()),
            Known::Skinny(raw) => (QWEN + 6, std::ptr::from_ref(raw).cast()),
            Known::Shared(raw) => (QWEN + 7, std::ptr::from_ref(raw).cast()),
            Known::Inject(raw) => (QWEN + 8, std::ptr::from_ref(raw).cast()),
            Known::Indexed(raw) => (QWEN + 9, std::ptr::from_ref(raw).cast()),
            Known::GreedyHalf(raw) => (QWEN + 10, std::ptr::from_ref(raw).cast()),
            Known::Expand(raw) => (QWEN + 11, std::ptr::from_ref(raw).cast()),
            Known::Lexical(raw) => (QWEN + 12, std::ptr::from_ref(raw).cast()),
            Known::DeltaProject(raw) => (QWEN + 13, std::ptr::from_ref(raw).cast()),
            Known::DeltaPart(raw) => (QWEN + 14, std::ptr::from_ref(raw).cast()),
            Known::IndexedProject(raw) => (QWEN + 15, std::ptr::from_ref(raw).cast()),
            Known::IndexedPart(raw) => (QWEN + 16, std::ptr::from_ref(raw).cast()),
            Known::QwenOut(raw) => (QWEN + 17, std::ptr::from_ref(raw).cast()),
            Known::QwenMix(raw) => (QWEN + 18, std::ptr::from_ref(raw).cast()),
            Known::QwenRoute(raw) => (QWEN + 19, std::ptr::from_ref(raw).cast()),
            Known::QwenSend(raw) => (QWEN + 20, std::ptr::from_ref(raw).cast()),
            Known::QwenLexical(raw) => (QWEN + 21, std::ptr::from_ref(raw).cast()),
            Known::QwenBest(raw) => (QWEN + 22, std::ptr::from_ref(raw).cast()),
            Known::NanoProject(raw) => (NANO + 1, std::ptr::from_ref(raw).cast()),
            Known::ReadThree(raw) => (NANO + 2, std::ptr::from_ref(raw).cast()),
            Known::Gdp(raw) => (NANO + 3, std::ptr::from_ref(raw).cast()),
            Known::NanoWide(raw) => (NANO + 4, std::ptr::from_ref(raw).cast()),
            Known::ChooseTen(raw) => (NANO + 5, std::ptr::from_ref(raw).cast()),
            Known::Latent(raw) => (NANO + 6, std::ptr::from_ref(raw).cast()),
            Known::NanoLatent(raw) => (NANO + 7, std::ptr::from_ref(raw).cast()),
            Known::Squared(raw) => (NANO + 8, std::ptr::from_ref(raw).cast()),
            Known::IndexKeys(raw) => (NANO + 9, std::ptr::from_ref(raw).cast()),
            Known::SparseMqa(raw) => (NANO + 10, std::ptr::from_ref(raw).cast()),
            Known::Prior(raw) => (NANO + 11, std::ptr::from_ref(raw).cast()),
            Known::Table(raw) => (NANO + 12, std::ptr::from_ref(raw).cast()),
            Known::Rms(raw) => (NANO + 13, std::ptr::from_ref(raw).cast()),
            Known::Pair(raw) => (NANO + 14, std::ptr::from_ref(raw).cast()),
            Known::DraftKeys(raw) => (NANO + 15, std::ptr::from_ref(raw).cast()),
            Known::Branch(raw) => (NANO + 16, std::ptr::from_ref(raw).cast()),
            Known::DraftSearch(raw) => (NANO + 17, std::ptr::from_ref(raw).cast()),
            Known::Guess(raw) => (NANO + 18, std::ptr::from_ref(raw).cast()),
            Known::Tiles(raw) => (NANO + 19, std::ptr::from_ref(raw).cast()),
            Known::Winner(raw) => (NANO + 20, std::ptr::from_ref(raw).cast()),
            Known::QwenDelta(raw) => (QWEN + 23, std::ptr::from_ref(raw).cast()),
            Known::QwenIndexed(raw) => (QWEN + 24, std::ptr::from_ref(raw).cast()),
            Known::QwenPackedOut(raw) => (QWEN + 25, std::ptr::from_ref(raw).cast()),
            Known::M8(raw) => (QWEN + 26, std::ptr::from_ref(raw).cast()),
            Known::Scan(raw) => (QWEN + 28, std::ptr::from_ref(raw).cast()),
            Known::Pick(raw) => (QWEN + 29, std::ptr::from_ref(raw).cast()),
            Known::QwenM8(raw) => (QWEN + 27, std::ptr::from_ref(raw).cast()),
            Known::States(raw) => (LAYERS + 1, std::ptr::from_ref(raw).cast()),
            Known::Chosen(raw) => (LAYERS + 2, std::ptr::from_ref(raw).cast()),
            Known::SizedTap(raw) => (LAYERS + 3, std::ptr::from_ref(raw).cast()),
            Known::StatesOne(raw) => (LAYERS + 4, std::ptr::from_ref(raw).cast()),
            Known::ChosenOne(raw) => (LAYERS + 5, std::ptr::from_ref(raw).cast()),
            Known::StatesTwelveOne(raw) => (LAYERS + 6, std::ptr::from_ref(raw).cast()),
            Known::ChosenTwelveOne(raw) => (LAYERS + 7, std::ptr::from_ref(raw).cast()),
        };
        One { kind, door }
    }
}

impl Kernels {
    /// Opens the libraries in this folder; one that was built for other doors is refused.
    pub fn open(folder: &Path) -> Done<Self> {
        // Each kernel library is opened from a private copy. Its original neighbours
        // aren't visible through $ORIGIN. Load a local toolkit library by name first.
        const LT: &str = "libcublasLt.so.12";
        let missing = || card::Fault::refused("The engine needs NVIDIA cuBLASLt from CUDA 12.8 in $CUDA/lib64 or beside the kernel libraries.");
        let beside = folder.join(LT);
        let selected = if beside.try_exists().map_err(|_| missing())? {
            Some(beside)
        } else {
            std::env::var_os("CUDA").map(|cuda| Path::new(&cuda).join("lib64").join(LT))
        };
        if let Some(path) = selected {
            Library::open(path.to_str().ok_or_else(missing)?).map_err(|_| missing())?;
        }
        // Without an explicit path the loader uses the build's runpath.
        let doors = made::Kernels::open(folder).map_err(|e| match &e.what {
            card::What::Library { reason, .. } if reason.starts_with(LT) => missing(),
            _ => e,
        })?;
        let library = Library::own(&file(folder, "round")?)?;
        // SAFETY: the signatures of kernels/round/list.h and letter.h; the library is the one whose fingerprint was looked at above.
        let (list, qwen_list, nano_list, layers_list) =
            unsafe { (library.entry("round_list")?, library.entry("round_qwen_list")?, library.entry("round_nano_list")?, library.entry("round_qwen_layers_list")?) };
        // SAFETY: as before.
        let (letter, why) = unsafe { (library.entry("round_letter")?, library.entry("round_why")?) };
        Ok(Self { doors, list, qwen_list, nano_list, layers_list, letter, why })
    }

    /// Makes ready on this card what must be ready before anything waits. Once a card, at the start.
    pub fn prepare<'id>(&self, on: &impl Orders<'id>) -> Done {
        self.doors.prepare(on)
    }

    /// Puts one program in line.
    pub fn launch<'id>(&self, on: &impl Orders<'id>, ground: &Ground<'id>, launch: &Launch) -> Done {
        self.doors.launch(on, ground, launch)
    }

    /// So many bytes the list of a walk over so many launches has at most.
    pub const fn list_bytes(launches: usize) -> u64 {
        (4 * launches * size_of::<StepBytes>()) as u64
    }

    /// The whole row of launches, with a walk wherever one can do at least `worth` of those that follow each other. Needs no card: addresses go in, numbers come out.
    /// Each launch is made ready for the library once: a round has some five hundred, and one of several chats is often no walk anywhere.
    pub fn joins(&self, ground: &Ground, launches: &[Launch], worth: usize) -> Done<Vec<Piece>> {
        let known = launches.iter().map(|launch| Known::of(launch, ground).transpose()).collect::<Done<Vec<_>>>()?;
        let family = |one: &One| one.kind & !255;
        let mut steps: Vec<StepBytes> = vec![[0; 12]; 4 * launches.len()];
        let (mut out, mut at) = (vec![], 0);
        while at < launches.len() {
            let mut ones: Vec<One> = known[at..].iter().map_while(Option::as_ref).map(Known::one).collect();
            let Some(base) = ones.first().map(family) else {
                out.push(Piece::Launch(at));
                at += 1;
                continue;
            };
            ones.truncate(ones.iter().take_while(|one| family(one) == base).count());
            for one in &mut ones {
                one.kind -= base;
            }
            let end = at + ones.len();
            while at < end {
                match self.prefix(base, &ones[ones.len() - (end - at)..], &mut steps)?.filter(|joined| joined.launches >= worth) {
                    Some(joined) => {
                        at += joined.launches;
                        out.push(Piece::Walk(joined));
                    }
                    None => {
                        out.push(Piece::Launch(at));
                        at += 1;
                    }
                }
            }
        }
        Ok(out)
    }

    /// As many of these, from the first on, as one walk does; none if it cannot do the first. `steps`: room to write in, four a launch and all zero, and left so:
    /// equal walks have equal lists, whatever was written there before.
    fn prefix(&self, base: i32, ones: &[One], steps: &mut [StepBytes]) -> Done<Option<Joined>> {
        let build = match base {
            0 => self.list,
            QWEN => self.qwen_list,
            NANO => self.nano_list,
            LAYERS => self.layers_list,
            _ => unreachable!(),
        };
        // SAFETY: `ones` point into what the caller keeps; `steps` has the room that is named.
        let taken = unsafe { build(ones.as_ptr(), ones.len() as i32, steps.as_mut_ptr().cast(), steps.len() as i32) };
        // The launch that ends a walk may have left steps of its own behind the last that counts.
        let written = steps.len().min(taken.steps.max(0) as usize + 4);
        if taken.launches == 0 {
            steps[..written].fill([0; 12]);
            return Ok(None);
        }
        if !(1..=ones.len() as i32).contains(&taken.launches) || !(1..=steps.len() as i32).contains(&taken.steps) {
            return answer("round_list", taken.launches, self.why).map(|()| None);
        }
        let list = steps[..taken.steps as usize].iter().flatten().flat_map(|word| word.to_ne_bytes()).collect();
        steps[..written].fill([0; 12]);
        let program = match (base, taken.cards) {
            (NANO, _) if taken.several == 1 => Program::NanoDraft { rows: taken.rows },
            (0, cards) => Program::Muse { heads: taken.heads, cards, several: taken.several, rows: taken.rows },
            (QWEN, 1) => Program::Qwen,
            (QWEN, cards @ (2 | 4)) => Program::QwenCards { cards },
            (QWEN, _) => return Err(card::Fault::refused("round_qwen_list returned an invalid card count")),
            (NANO, _) => Program::Nano { rows: taken.rows },
            (LAYERS, 1) if taken.several == 1 => Program::QwenLayersTwelveOne { second: taken.heads, rows: taken.rows },
            (LAYERS, 1) => Program::QwenLayersOne { second: taken.heads, rows: taken.rows },
            (LAYERS, 4) => Program::QwenLayers { second: taken.heads, rows: taken.rows },
            (LAYERS, _) => return Err(card::Fault::refused("round_qwen_layers_list returned an invalid card count")),
            _ => unreachable!(),
        };
        Ok(Some(Joined { launches: taken.launches as usize, steps: taken.steps, program, list }))
    }
}
