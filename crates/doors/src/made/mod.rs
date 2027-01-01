// SPDX-License-Identifier: Apache-2.0
// made by doors-make from kernels/*/doors.def. Do not change it here.

use crate::parts::*;

pub mod attention;
pub mod draft;
pub mod draw;
pub mod experts;
pub mod head;
pub mod links;
pub mod multiply;
pub mod norm;
pub mod round;
pub mod state;
pub mod vision;

/// Every library, opened.
pub struct Kernels {
    attention: attention::Attention,
    draft: draft::Draft,
    draw: draw::Draw,
    experts: experts::Experts,
    head: head::Head,
    links: links::Links,
    multiply: multiply::Multiply,
    norm: norm::Norm,
    round: round::Round,
    state: state::State,
    vision: vision::Vision,
}

/// One card program with everything it needs: plain data, so that a round is a list that can be looked at without a card.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Launch {
    AttentionRoundWindow(attention::RoundWindow),
    AttentionRoundAll(attention::RoundAll),
    AttentionRoundsWindow(attention::RoundsWindow),
    AttentionRoundsAll(attention::RoundsAll),
    AttentionKeepWindow(attention::KeepWindow),
    AttentionKeepAll(attention::KeepAll),
    AttentionPromptWindow(attention::PromptWindow),
    AttentionPromptAll(attention::PromptAll),
    AttentionIndexed(attention::Indexed),
    AttentionIndexKeys(attention::IndexKeys),
    AttentionNanoRead(attention::NanoRead),
    AttentionNanoReadRaw(attention::NanoReadRaw),
    AttentionNanoReadTp(attention::NanoReadTp),
    AttentionNanoReadRank(attention::NanoReadRank),
    AttentionNanoReadLong(attention::NanoReadLong),
    AttentionNanoPass(attention::NanoPass),
    AttentionNanoPassAsks(attention::NanoPassAsks),
    AttentionSparseMqa(attention::SparseMqa),
    AttentionLatentAsk(attention::LatentAsk),
    AttentionLatentRoundAsk(attention::LatentRoundAsk),
    AttentionLatentPromptAsk(attention::LatentPromptAsk),
    AttentionLatentSplit(attention::LatentSplit),
    AttentionLatentQuery(attention::LatentQuery),
    AttentionLatentQueries(attention::LatentQueries),
    AttentionLatentGroups(attention::LatentGroups),
    AttentionLatentBack(attention::LatentBack),
    AttentionLatentEngram(attention::LatentEngram),
    AttentionEightSplit(attention::EightSplit),
    AttentionEightSolo(attention::EightSolo),
    AttentionEightQuery(attention::EightQuery),
    AttentionEightGroups(attention::EightGroups),
    AttentionEightBack(attention::EightBack),
    AttentionEightEngram(attention::EightEngram),
    AttentionLatentPair(attention::LatentPair),
    AttentionLatentSingle(attention::LatentSingle),
    AttentionLatentPromptPair(attention::LatentPromptPair),
    AttentionLatentPromptSingle(attention::LatentPromptSingle),
    AttentionLatentStore(attention::LatentStore),
    AttentionLatentNear(attention::LatentNear),
    AttentionLatentRead(attention::LatentRead),
    AttentionLatentSeek(attention::LatentSeek),
    AttentionLatentOwn(attention::LatentOwn),
    AttentionLatentSend(attention::LatentSend),
    AttentionLatentContend(attention::LatentContend),
    AttentionLatentBest(attention::LatentBest),
    AttentionLatentBestRemap(attention::LatentBestRemap),
    AttentionLatentWide(attention::LatentWide),
    AttentionLatentNorm128(attention::LatentNorm128),
    AttentionLatentNorm512(attention::LatentNorm512),
    AttentionLatentNorm1280(attention::LatentNorm1280),
    AttentionLatentWindow(attention::LatentWindow),
    AttentionLatentFew(attention::LatentFew),
    AttentionLatentScores(attention::LatentScores),
    AttentionLatentValues(attention::LatentValues),
    AttentionLatentPublish(attention::LatentPublish),
    AttentionLatentClear(attention::LatentClear),
    AttentionLatentHigh(attention::LatentHigh),
    AttentionLatentLow(attention::LatentLow),
    AttentionLatentCounts(attention::LatentCounts),
    AttentionLatentPick(attention::LatentPick),
    AttentionLatentPack(attention::LatentPack),
    AttentionLatentPlace(attention::LatentPlace),
    AttentionLatentPush(attention::LatentPush),
    AttentionLatentTake(attention::LatentTake),
    AttentionLatentLong(attention::LatentLong),
    AttentionLatentCut(attention::LatentCut),
    AttentionLatentBlocks(attention::LatentBlocks),
    AttentionLatentRefine(attention::LatentRefine),
    AttentionLatentFp8(attention::LatentFp8),
    AttentionLatentWindow32(attention::LatentWindow32),
    AttentionLatentValues32(attention::LatentValues32),
    AttentionLatent(attention::Latent),
    AttentionCompress(attention::Compress),
    AttentionSelect(attention::Select),
    AttentionAttend(attention::Attend),
    AttentionLatentFrame(attention::LatentFrame),
    AttentionLatentScan(attention::LatentScan),
    AttentionLatentSum(attention::LatentSum),
    AttentionLatentPost(attention::LatentPost),
    AttentionLatentRemap(attention::LatentRemap),
    AttentionLatentMixed(attention::LatentMixed),
    AttentionEightMixed(attention::EightMixed),
    AttentionEightNear(attention::EightNear),
    AttentionLatentAttend(attention::LatentAttend),
    AttentionLatentRaw(attention::LatentRaw),
    AttentionLatentClock(attention::LatentClock),
    AttentionEightClock(attention::EightClock),
    AttentionLatentFinish(attention::LatentFinish),
    AttentionLatentSolo(attention::LatentSolo),
    AttentionLatentReset(attention::LatentReset),
    AttentionLatentAppend(attention::LatentAppend),
    AttentionLatentSeekMixed(attention::LatentSeekMixed),
    AttentionLatentIndexClock(attention::LatentIndexClock),
    AttentionEightIndexAsk(attention::EightIndexAsk),
    AttentionLatentShare(attention::LatentShare),
    AttentionLatentShort(attention::LatentShort),
    AttentionEightSeekMixed(attention::EightSeekMixed),
    AttentionEightOwn(attention::EightOwn),
    AttentionEightShare(attention::EightShare),
    AttentionEightSend(attention::EightSend),
    AttentionEightContend(attention::EightContend),
    AttentionEightBest(attention::EightBest),
    AttentionEightWide(attention::EightWide),
    AttentionEightShort(attention::EightShort),
    AttentionLatentClockBoth(attention::LatentClockBoth),
    AttentionLatentCompressPair(attention::LatentCompressPair),
    AttentionLatentCompressSingle(attention::LatentCompressSingle),
    AttentionEightCompressPair(attention::EightCompressPair),
    AttentionEightCompressSingle(attention::EightCompressSingle),
    AttentionLatentPrompt8(attention::LatentPrompt8),
    AttentionLatentPrompt5(attention::LatentPrompt5),
    AttentionIndexedProject(attention::IndexedProject),
    AttentionIndexedPart(attention::IndexedPart),
    AttentionQwenHeads(attention::QwenHeads),
    AttentionQwenHeadsOne(attention::QwenHeadsOne),
    AttentionQwenHeadsTwelveOne(attention::QwenHeadsTwelveOne),
    AttentionQwenHeadsWideOne(attention::QwenHeadsWideOne),
    AttentionQwenHeadsWideTwelveOne(attention::QwenHeadsWideTwelveOne),
    AttentionLatentPromptSplit(attention::LatentPromptSplit),
    AttentionLatentPromptRead(attention::LatentPromptRead),
    AttentionLatentPromptHot(attention::LatentPromptHot),
    AttentionLatentPromptKeys(attention::LatentPromptKeys),
    AttentionLatentPromptPlace(attention::LatentPromptPlace),
    AttentionLatentPromptSpread(attention::LatentPromptSpread),
    AttentionLatentPromptScatter(attention::LatentPromptScatter),
    AttentionLatentPromptMeet(attention::LatentPromptMeet),
    AttentionLatentPromptProduct(attention::LatentPromptProduct),
    AttentionLatentPromptOutput(attention::LatentPromptOutput),
    AttentionLatentPromptDown(attention::LatentPromptDown),
    AttentionLatentPromptExpand(attention::LatentPromptExpand),
    AttentionLatentPromptPush(attention::LatentPromptPush),
    AttentionLatentPromptTake(attention::LatentPromptTake),
    AttentionLatentPromptQueries(attention::LatentPromptQueries),
    AttentionLatentPromptWeights(attention::LatentPromptWeights),
    AttentionLatentPromptClock(attention::LatentPromptClock),
    AttentionQwenLongIndex(attention::QwenLongIndex),
    AttentionQwenLongInner(attention::QwenLongInner),
    AttentionQwenLongIndexOne(attention::QwenLongIndexOne),
    AttentionInkTable(attention::InkTable),
    AttentionInkLocal(attention::InkLocal),
    AttentionInkGlobal(attention::InkGlobal),
    AttentionRoundEight(attention::RoundEight),
    AttentionRoundsEight(attention::RoundsEight),
    AttentionKeepEight(attention::KeepEight),
    AttentionPromptEight(attention::PromptEight),
    DraftTap(draft::Tap),
    DraftFollow(draft::Follow),
    DraftShift(draft::Shift),
    DraftFeatures(draft::Features),
    DraftRemember(draft::Remember),
    DraftBegin(draft::Begin),
    DraftShiftEight(draft::ShiftEight),
    DraftProject(draft::Project),
    DraftFilter(draft::Filter),
    DraftJoin(draft::Join),
    DraftProduct(draft::Product),
    DraftTurn(draft::Turn),
    DraftLook(draft::Look),
    DraftCollect(draft::Collect),
    DraftMasks(draft::Masks),
    DraftLists(draft::Lists),
    DraftRank(draft::Rank),
    DraftEdges(draft::Edges),
    DraftPropose(draft::Propose),
    DraftSizedTap(draft::SizedTap),
    DraftSizedTapTen(draft::SizedTapTen),
    DraftHalfFeatures(draft::HalfFeatures),
    DraftHalfFeaturesTen(draft::HalfFeaturesTen),
    DraftSizedFilter(draft::SizedFilter),
    DraftSizedTurn(draft::SizedTurn),
    DraftSizedLists(draft::SizedLists),
    DraftSizedRank(draft::SizedRank),
    DraftSizedEdges(draft::SizedEdges),
    DraftPair(draft::Pair),
    DraftPrior(draft::Prior),
    DraftBranch(draft::Branch),
    DraftResidual(draft::Residual),
    DraftSparkVerify(draft::SparkVerify),
    DraftSparkVerifyFour(draft::SparkVerifyFour),
    DraftSparkAttend(draft::SparkAttend),
    DraftSparkAttendMany(draft::SparkAttendMany),
    DraftSparkContext(draft::SparkContext),
    DraftSparkContextMany(draft::SparkContextMany),
    DraftSparkHead(draft::SparkHead),
    DraftSparkChain(draft::SparkChain),
    DraftSparkChainFour(draft::SparkChainFour),
    DraftSparkChainFourMany(draft::SparkChainFourMany),
    DraftSparkDraw(draft::SparkDraw),
    DraftSparkWeigh(draft::SparkWeigh),
    DraftSparkLast(draft::SparkLast),
    DraftSparkDrawFour(draft::SparkDrawFour),
    DraftSparkWeighFour(draft::SparkWeighFour),
    DraftSparkLastFour(draft::SparkLastFour),
    DraftSparkOpen(draft::SparkOpen),
    DraftSparkOpenMany(draft::SparkOpenMany),
    DraftSparkUp(draft::SparkUp),
    DraftSparkUpMany(draft::SparkUpMany),
    DraftSparkDown(draft::SparkDown),
    DraftSparkDownMany(draft::SparkDownMany),
    DraftSparkSettle(draft::SparkSettle),
    DraftSparkSettleMany(draft::SparkSettleMany),
    DraftVerify(draft::Verify),
    DraftContext(draft::Context),
    DraftMarkov(draft::Markov),
    DraftQwenHead(draft::QwenHead),
    DraftQwenHistory(draft::QwenHistory),
    DraftDenseSeed(draft::DenseSeed),
    DraftDenseJoin(draft::DenseJoin),
    DraftDenseKeep(draft::DenseKeep),
    DraftDenseKeepFour(draft::DenseKeepFour),
    DraftCausal(draft::Causal),
    DraftQwenPast(draft::QwenPast),
    DraftQwenPastOne(draft::QwenPastOne),
    DraftQwenPastTen(draft::QwenPastTen),
    DraftQwenPastTenOne(draft::QwenPastTenOne),
    DraftQwenBlock(draft::QwenBlock),
    DraftQwenBlockOne(draft::QwenBlockOne),
    DraftQwenBlockFour(draft::QwenBlockFour),
    DraftQwenBlockFourOne(draft::QwenBlockFourOne),
    DraftQwenRings(draft::QwenRings),
    DraftChain(draft::Chain),
    DraftSparkStamp(draft::SparkStamp),
    DraftSparkConfirm(draft::SparkConfirm),
    DraftSparkConfirmWide(draft::SparkConfirmWide),
    DraftSparkFlat(draft::SparkFlat),
    DraftSparkNote(draft::SparkNote),
    DraftSparkLogits(draft::SparkLogits),
    DraftSparkPanel(draft::SparkPanel),
    DraftSparkScan(draft::SparkScan),
    DraftSparkSift(draft::SparkSift),
    DraftSparkFlatHead(draft::SparkFlatHead),
    DraftSparkFlatHeadMulti(draft::SparkFlatHeadMulti),
    DraftSparkScanMany(draft::SparkScanMany),
    DraftSparkChainHeadMulti(draft::SparkChainHeadMulti),
    DraftSparkSiftConfirm(draft::SparkSiftConfirm),
    DraftSparkSiftConfirmMany(draft::SparkSiftConfirmMany),
    DraftNanoKeys(draft::NanoKeys),
    DraftNanoSearch(draft::NanoSearch),
    DraftQwenScreen(draft::QwenScreen),
    DraftQwenJoin(draft::QwenJoin),
    DraftQwenPick(draft::QwenPick),
    DraftQwenPickOne(draft::QwenPickOne),
    DraftBeginHalf(draft::BeginHalf),
    DrawTiles(draw::Tiles),
    DrawChoose(draw::Choose),
    DrawPick(draw::Pick),
    DrawAdjust(draw::Adjust),
    DrawMask(draw::Mask),
    DrawLogprobs(draw::Logprobs),
    ExpertsRoute(experts::Route),
    ExpertsSkinny(experts::Skinny),
    ExpertsShared(experts::Shared),
    ExpertsDirect(experts::Direct),
    ExpertsSquared(experts::Squared),
    ExpertsNanoReadJoin(experts::NanoReadJoin),
    ExpertsNanoReadTail(experts::NanoReadTail),
    ExpertsNanoReadDown(experts::NanoReadDown),
    ExpertsNanoReadLinear(experts::NanoReadLinear),
    ExpertsNanoReadRouter(experts::NanoReadRouter),
    ExpertsChooseTen(experts::ChooseTen),
    ExpertsLatent(experts::Latent),
    ExpertsNanoReadBeside(experts::NanoReadBeside),
    ExpertsNanoPassMix(experts::NanoPassMix),
    ExpertsNanoRead(experts::NanoRead),
    ExpertsRankSlots(experts::RankSlots),
    ExpertsBank(experts::Bank),
    ExpertsSixMoe(experts::SixMoe),
    ExpertsSixBalance(experts::SixBalance),
    ExpertsEightMoe(experts::EightMoe),
    ExpertsEightBalance(experts::EightBalance),
    ExpertsFlashRead(experts::FlashRead),
    ExpertsFlashThird(experts::FlashThird),
    ExpertsFlashAct(experts::FlashAct),
    ExpertsFlashJoin(experts::FlashJoin),
    ExpertsFlashJoinPost(experts::FlashJoinPost),
    ExpertsQwenRoute(experts::QwenRoute),
    ExpertsQwenSend(experts::QwenSend),
    ExpertsQwenMoe(experts::QwenMoe),
    ExpertsQwenMoeOne(experts::QwenMoeOne),
    ExpertsQwenMoeTwelveOne(experts::QwenMoeTwelveOne),
    ExpertsQwenWideOne(experts::QwenWideOne),
    ExpertsQwenWideTwelveOne(experts::QwenWideTwelveOne),
    ExpertsQwenPostOne(experts::QwenPostOne),
    ExpertsFlashLogits(experts::FlashLogits),
    ExpertsFlashChoose(experts::FlashChoose),
    ExpertsQwenLongRoute(experts::QwenLongRoute),
    ExpertsQwenRows(experts::QwenRows),
    ExpertsQwenRowsOne(experts::QwenRowsOne),
    ExpertsQwenSharedOne(experts::QwenSharedOne),
    ExpertsQwenShortGate(experts::QwenShortGate),
    ExpertsPlacedSix(experts::PlacedSix),
    ExpertsPlacedRead(experts::PlacedRead),
    ExpertsKeep(experts::Keep),
    ExpertsKeepSix(experts::KeepSix),
    ExpertsForget(experts::Forget),
    ExpertsTimeRead(experts::TimeRead),
    ExpertsSplitRead(experts::SplitRead),
    ExpertsPrefetchRead(experts::PrefetchRead),
    ExpertsSplitSweep(experts::SplitSweep),
    ExpertsSweepSend(experts::SweepSend),
    ExpertsSweepSum(experts::SweepSum),
    ExpertsBankChoose(experts::BankChoose),
    ExpertsRefill(experts::Refill),
    ExpertsBankBring(experts::BankBring),
    ExpertsBankRest(experts::BankRest),
    ExpertsBankGate(experts::BankGate),
    ExpertsBankDown(experts::BankDown),
    ExpertsBankKeep(experts::BankKeep),
    ExpertsSweepPost(experts::SweepPost),
    ExpertsHostSix(experts::HostSix),
    ExpertsHostPost(experts::HostPost),
    ExpertsHostSum(experts::HostSum),
    ExpertsExl3Read(experts::Exl3Read),
    ExpertsMixedRead(experts::MixedRead),
    ExpertsCrewSix(experts::CrewSix),
    ExpertsCrewEight(experts::CrewEight),
    HeadCapped(head::Capped),
    HeadGreedyHalf(head::GreedyHalf),
    HeadShortlist(head::Shortlist),
    HeadGuess(head::Guess),
    HeadWinner(head::Winner),
    HeadScan(head::Scan),
    HeadNanoSift(head::NanoSift),
    HeadQwenSift(head::QwenSift),
    HeadQwenSiftOne(head::QwenSiftOne),
    HeadQwenSiftWideOne(head::QwenSiftWideOne),
    LinksAttend(links::Attend),
    LinksSum(links::Sum),
    LinksSumRows(links::SumRows),
    LinksSumPosted(links::SumPosted),
    LinksSandwich(links::Sandwich),
    LinksFinish(links::Finish),
    LinksKeep(links::Keep),
    LinksInlet(links::Inlet),
    LinksOutlet(links::Outlet),
    LinksBest(links::Best),
    LinksTiles(links::Tiles),
    LinksScores(links::Scores),
    LinksTable(links::Table),
    LinksShift(links::Shift),
    LinksRemember(links::Remember),
    LinksLook(links::Look),
    LinksRank(links::Rank),
    LinksPropose(links::Propose),
    LinksStage(links::Stage),
    LinksReceipt(links::Receipt),
    LinksStageEight(links::StageEight),
    LinksReceiptMulti(links::ReceiptMulti),
    LinksDeal(links::Deal),
    LinksOwn(links::Own),
    LinksSpread(links::Spread),
    LinksTap(links::Tap),
    LinksFeatures(links::Features),
    LinksQwenSum(links::QwenSum),
    LinksQwenBest(links::QwenBest),
    LinksQwenScores(links::QwenScores),
    LinksNanoWide(links::NanoWide),
    LinksNanoLatent(links::NanoLatent),
    LinksCarry(links::Carry),
    LinksSixSettle(links::SixSettle),
    LinksHostSettle(links::HostSettle),
    LinksSixGather(links::SixGather),
    LinksSixSettleTap(links::SixSettleTap),
    LinksHostSettleTap(links::HostSettleTap),
    LinksEightSettle(links::EightSettle),
    LinksEightSettleTap(links::EightSettleTap),
    LinksEightGather(links::EightGather),
    LinksQwenOut(links::QwenOut),
    LinksShuttle(links::Shuttle),
    LinksQwenLongOut(links::QwenLongOut),
    LinksQwenLongSend(links::QwenLongSend),
    LinksQwenLongGather(links::QwenLongGather),
    LinksQwenLongReduce(links::QwenLongReduce),
    LinksQwenShareHeads(links::QwenShareHeads),
    LinksQwenOwnHeads(links::QwenOwnHeads),
    LinksQwenShareExperts(links::QwenShareExperts),
    LinksQwenLongMix(links::QwenLongMix),
    LinksQwenFirstMix(links::QwenFirstMix),
    LinksQwenDelta(links::QwenDelta),
    LinksQwenIndexed(links::QwenIndexed),
    LinksQwenPackedOut(links::QwenPackedOut),
    LinksQwenPick(links::QwenPick),
    LinksQwenLexicalGather(links::QwenLexicalGather),
    LinksQwenRank(links::QwenRank),
    LinksQwenProject(links::QwenProject),
    LinksInkMix(links::InkMix),
    LinksInkExit16(links::InkExit16),
    LinksInkExit32(links::InkExit32),
    LinksInkExit47(links::InkExit47),
    LinksTwelve(links::Twelve),
    LinksAttendEight(links::AttendEight),
    MultiplyPlain(multiply::Plain),
    MultiplySplit(multiply::Split),
    MultiplySilu(multiply::Silu),
    MultiplyTallPlain(multiply::TallPlain),
    MultiplyTallSplit(multiply::TallSplit),
    MultiplyTallSilu(multiply::TallSilu),
    MultiplyLtPlain(multiply::LtPlain),
    MultiplyLtSplit(multiply::LtSplit),
    MultiplyLtSilu(multiply::LtSilu),
    MultiplyTallTaps(multiply::TallTaps),
    MultiplyNanoPanel(multiply::NanoPanel),
    MultiplyHalfRows(multiply::HalfRows),
    MultiplyQpn8(multiply::Qpn8),
    MultiplyInkOpenLocal(multiply::InkOpenLocal),
    MultiplyInkOpenGlobal(multiply::InkOpenGlobal),
    MultiplyInkOpenOut(multiply::InkOpenOut),
    MultiplyInkWide(multiply::InkWide),
    MultiplyTwelvePlain(multiply::TwelvePlain),
    MultiplyTwelveSplit(multiply::TwelveSplit),
    MultiplyTwelveSilu(multiply::TwelveSilu),
    MultiplyTwelveDeal(multiply::TwelveDeal),
    MultiplyTwelveRows(multiply::TwelveRows),
    NormFirst(norm::First),
    NormSandwich(norm::Sandwich),
    NormRms(norm::Rms),
    NormFirstHalf(norm::FirstHalf),
    RoundWalk(round::Walk),
    RoundQwen(round::Qwen),
    RoundQwenCards(round::QwenCards),
    RoundNano(round::Nano),
    RoundNanoDraft(round::NanoDraft),
    RoundQwenLayers(round::QwenLayers),
    RoundQwenLayersOne(round::QwenLayersOne),
    RoundQwenLayersTwelveOne(round::QwenLayersTwelveOne),
    StateExpand(state::Expand),
    StateMix(state::Mix),
    StateInject(state::Inject),
    StateLexical(state::Lexical),
    StateDelta(state::Delta),
    StateAddMix(state::AddMix),
    StateTriple(state::Triple),
    StateReadThree(state::ReadThree),
    StateWriteThree(state::WriteThree),
    StateNanoReadLatent(state::NanoReadLatent),
    StateNanoReadOwn(state::NanoReadOwn),
    StateNanoBetween(state::NanoBetween),
    StateNanoWords(state::NanoWords),
    StateNanoFinal(state::NanoFinal),
    StateNanoReadShare(state::NanoReadShare),
    StateNanoReadUp(state::NanoReadUp),
    StateNanoReadRows(state::NanoReadRows),
    StateNanoReadWide(state::NanoReadWide),
    StateNanoRead(state::NanoRead),
    StateGdp(state::Gdp),
    StateSeed(state::Seed),
    StateSeedStamp(state::SeedStamp),
    StateSeedStampMany(state::SeedStampMany),
    StateEngram(state::Engram),
    StateEngramRows(state::EngramRows),
    StateEngramGate(state::EngramGate),
    StateEngramRows8(state::EngramRows8),
    StateEngramGate8(state::EngramGate8),
    StateSinkhorn(state::Sinkhorn),
    StateTransport(state::Transport),
    StateTap(state::Tap),
    StateDeltaProject(state::DeltaProject),
    StateDeltaPart(state::DeltaPart),
    StateQwenMix(state::QwenMix),
    StateQwenMixer(state::QwenMixer),
    StateQwenDelta(state::QwenDelta),
    StateQwenFeatures(state::QwenFeatures),
    StateQwenLexed(state::QwenLexed),
    StateQwenSettle(state::QwenSettle),
    StateQwenMixerOne(state::QwenMixerOne),
    StateQwenMixerTwelveOne(state::QwenMixerTwelveOne),
    StateQwenDeltaOne(state::QwenDeltaOne),
    StateQwenDeltaTwelveOne(state::QwenDeltaTwelveOne),
    StateQwenDeltaWideTwelveOne(state::QwenDeltaWideTwelveOne),
    StateQwenOpenTwelve(state::QwenOpenTwelve),
    StateQwenSettleOne(state::QwenSettleOne),
    StateQwenFeaturesOne(state::QwenFeaturesOne),
    StateQwenLexedOne(state::QwenLexedOne),
    StateQwenLexical(state::QwenLexical),
    StateFlashReadRows(state::FlashReadRows),
    StateFlashReadGate(state::FlashReadGate),
    StateFlashReadFold(state::FlashReadFold),
    StateFlashReadUpdate(state::FlashReadUpdate),
    StateFlashReadMix(state::FlashReadMix),
    StateFlashReadPost(state::FlashReadPost),
    StateFlashReadWrite(state::FlashReadWrite),
    StateFlashReadTap(state::FlashReadTap),
    StateQwenLongDelta(state::QwenLongDelta),
    StateQwenLongLexical(state::QwenLongLexical),
    StateM8(state::M8),
    StateAddM8(state::AddM8),
    StateQwenM8(state::QwenM8),
    StateQwenTurnDelta(state::QwenTurnDelta),
    StateQwenTurnLexical(state::QwenTurnLexical),
    StateQwenBlockDelta(state::QwenBlockDelta),
    StateQwenBlockDeltaOne(state::QwenBlockDeltaOne),
    StateQwenBlockInner(state::QwenBlockInner),
    StateQwenGather(state::QwenGather),
    StateQwenNgram(state::QwenNgram),
    StateQwenConvolve(state::QwenConvolve),
    VisionPatch(vision::Patch),
    VisionDense(vision::Dense),
    VisionStart(vision::Start),
    VisionCenter(vision::Center),
    VisionTurn(vision::Turn),
    VisionAttend(vision::Attend),
    VisionAdd(vision::Add),
    VisionGelu(vision::Gelu),
    VisionShuffle(vision::Shuffle),
    VisionPut(vision::Put),
    VisionFlashPatch(vision::FlashPatch),
    VisionFlashCenter(vision::FlashCenter),
    VisionFlashSplit(vision::FlashSplit),
    VisionFlashAttend(vision::FlashAttend),
    VisionFlashAdd(vision::FlashAdd),
    VisionFlashGate(vision::FlashGate),
    VisionFlashCells(vision::FlashCells),
    VisionFlashWiden(vision::FlashWiden),
    VisionFlashRows(vision::FlashRows),
    VisionFlashFrame(vision::FlashFrame),
    VisionFlashOver(vision::FlashOver),
    VisionQwenPatch(vision::QwenPatch),
    VisionQwenCenter(vision::QwenCenter),
    VisionQwenDense(vision::QwenDense),
    VisionQwenTurn(vision::QwenTurn),
    VisionQwenAttend(vision::QwenAttend),
    VisionQwenAdd(vision::QwenAdd),
    VisionQwenOver(vision::QwenOver),
}
impl From<attention::RoundWindow> for Launch {
    fn from(door: attention::RoundWindow) -> Self {
        Launch::AttentionRoundWindow(door)
    }
}
impl From<attention::RoundAll> for Launch {
    fn from(door: attention::RoundAll) -> Self {
        Launch::AttentionRoundAll(door)
    }
}
impl From<attention::RoundsWindow> for Launch {
    fn from(door: attention::RoundsWindow) -> Self {
        Launch::AttentionRoundsWindow(door)
    }
}
impl From<attention::RoundsAll> for Launch {
    fn from(door: attention::RoundsAll) -> Self {
        Launch::AttentionRoundsAll(door)
    }
}
impl From<attention::KeepWindow> for Launch {
    fn from(door: attention::KeepWindow) -> Self {
        Launch::AttentionKeepWindow(door)
    }
}
impl From<attention::KeepAll> for Launch {
    fn from(door: attention::KeepAll) -> Self {
        Launch::AttentionKeepAll(door)
    }
}
impl From<attention::PromptWindow> for Launch {
    fn from(door: attention::PromptWindow) -> Self {
        Launch::AttentionPromptWindow(door)
    }
}
impl From<attention::PromptAll> for Launch {
    fn from(door: attention::PromptAll) -> Self {
        Launch::AttentionPromptAll(door)
    }
}
impl From<attention::Indexed> for Launch {
    fn from(door: attention::Indexed) -> Self {
        Launch::AttentionIndexed(door)
    }
}
impl From<attention::IndexKeys> for Launch {
    fn from(door: attention::IndexKeys) -> Self {
        Launch::AttentionIndexKeys(door)
    }
}
impl From<attention::NanoRead> for Launch {
    fn from(door: attention::NanoRead) -> Self {
        Launch::AttentionNanoRead(door)
    }
}
impl From<attention::NanoReadRaw> for Launch {
    fn from(door: attention::NanoReadRaw) -> Self {
        Launch::AttentionNanoReadRaw(door)
    }
}
impl From<attention::NanoReadTp> for Launch {
    fn from(door: attention::NanoReadTp) -> Self {
        Launch::AttentionNanoReadTp(door)
    }
}
impl From<attention::NanoReadRank> for Launch {
    fn from(door: attention::NanoReadRank) -> Self {
        Launch::AttentionNanoReadRank(door)
    }
}
impl From<attention::NanoReadLong> for Launch {
    fn from(door: attention::NanoReadLong) -> Self {
        Launch::AttentionNanoReadLong(door)
    }
}
impl From<attention::NanoPass> for Launch {
    fn from(door: attention::NanoPass) -> Self {
        Launch::AttentionNanoPass(door)
    }
}
impl From<attention::NanoPassAsks> for Launch {
    fn from(door: attention::NanoPassAsks) -> Self {
        Launch::AttentionNanoPassAsks(door)
    }
}
impl From<attention::SparseMqa> for Launch {
    fn from(door: attention::SparseMqa) -> Self {
        Launch::AttentionSparseMqa(door)
    }
}
impl From<attention::LatentAsk> for Launch {
    fn from(door: attention::LatentAsk) -> Self {
        Launch::AttentionLatentAsk(door)
    }
}
impl From<attention::LatentRoundAsk> for Launch {
    fn from(door: attention::LatentRoundAsk) -> Self {
        Launch::AttentionLatentRoundAsk(door)
    }
}
impl From<attention::LatentPromptAsk> for Launch {
    fn from(door: attention::LatentPromptAsk) -> Self {
        Launch::AttentionLatentPromptAsk(door)
    }
}
impl From<attention::LatentSplit> for Launch {
    fn from(door: attention::LatentSplit) -> Self {
        Launch::AttentionLatentSplit(door)
    }
}
impl From<attention::LatentQuery> for Launch {
    fn from(door: attention::LatentQuery) -> Self {
        Launch::AttentionLatentQuery(door)
    }
}
impl From<attention::LatentQueries> for Launch {
    fn from(door: attention::LatentQueries) -> Self {
        Launch::AttentionLatentQueries(door)
    }
}
impl From<attention::LatentGroups> for Launch {
    fn from(door: attention::LatentGroups) -> Self {
        Launch::AttentionLatentGroups(door)
    }
}
impl From<attention::LatentBack> for Launch {
    fn from(door: attention::LatentBack) -> Self {
        Launch::AttentionLatentBack(door)
    }
}
impl From<attention::LatentEngram> for Launch {
    fn from(door: attention::LatentEngram) -> Self {
        Launch::AttentionLatentEngram(door)
    }
}
impl From<attention::EightSplit> for Launch {
    fn from(door: attention::EightSplit) -> Self {
        Launch::AttentionEightSplit(door)
    }
}
impl From<attention::EightSolo> for Launch {
    fn from(door: attention::EightSolo) -> Self {
        Launch::AttentionEightSolo(door)
    }
}
impl From<attention::EightQuery> for Launch {
    fn from(door: attention::EightQuery) -> Self {
        Launch::AttentionEightQuery(door)
    }
}
impl From<attention::EightGroups> for Launch {
    fn from(door: attention::EightGroups) -> Self {
        Launch::AttentionEightGroups(door)
    }
}
impl From<attention::EightBack> for Launch {
    fn from(door: attention::EightBack) -> Self {
        Launch::AttentionEightBack(door)
    }
}
impl From<attention::EightEngram> for Launch {
    fn from(door: attention::EightEngram) -> Self {
        Launch::AttentionEightEngram(door)
    }
}
impl From<attention::LatentPair> for Launch {
    fn from(door: attention::LatentPair) -> Self {
        Launch::AttentionLatentPair(door)
    }
}
impl From<attention::LatentSingle> for Launch {
    fn from(door: attention::LatentSingle) -> Self {
        Launch::AttentionLatentSingle(door)
    }
}
impl From<attention::LatentPromptPair> for Launch {
    fn from(door: attention::LatentPromptPair) -> Self {
        Launch::AttentionLatentPromptPair(door)
    }
}
impl From<attention::LatentPromptSingle> for Launch {
    fn from(door: attention::LatentPromptSingle) -> Self {
        Launch::AttentionLatentPromptSingle(door)
    }
}
impl From<attention::LatentStore> for Launch {
    fn from(door: attention::LatentStore) -> Self {
        Launch::AttentionLatentStore(door)
    }
}
impl From<attention::LatentNear> for Launch {
    fn from(door: attention::LatentNear) -> Self {
        Launch::AttentionLatentNear(door)
    }
}
impl From<attention::LatentRead> for Launch {
    fn from(door: attention::LatentRead) -> Self {
        Launch::AttentionLatentRead(door)
    }
}
impl From<attention::LatentSeek> for Launch {
    fn from(door: attention::LatentSeek) -> Self {
        Launch::AttentionLatentSeek(door)
    }
}
impl From<attention::LatentOwn> for Launch {
    fn from(door: attention::LatentOwn) -> Self {
        Launch::AttentionLatentOwn(door)
    }
}
impl From<attention::LatentSend> for Launch {
    fn from(door: attention::LatentSend) -> Self {
        Launch::AttentionLatentSend(door)
    }
}
impl From<attention::LatentContend> for Launch {
    fn from(door: attention::LatentContend) -> Self {
        Launch::AttentionLatentContend(door)
    }
}
impl From<attention::LatentBest> for Launch {
    fn from(door: attention::LatentBest) -> Self {
        Launch::AttentionLatentBest(door)
    }
}
impl From<attention::LatentBestRemap> for Launch {
    fn from(door: attention::LatentBestRemap) -> Self {
        Launch::AttentionLatentBestRemap(door)
    }
}
impl From<attention::LatentWide> for Launch {
    fn from(door: attention::LatentWide) -> Self {
        Launch::AttentionLatentWide(door)
    }
}
impl From<attention::LatentNorm128> for Launch {
    fn from(door: attention::LatentNorm128) -> Self {
        Launch::AttentionLatentNorm128(door)
    }
}
impl From<attention::LatentNorm512> for Launch {
    fn from(door: attention::LatentNorm512) -> Self {
        Launch::AttentionLatentNorm512(door)
    }
}
impl From<attention::LatentNorm1280> for Launch {
    fn from(door: attention::LatentNorm1280) -> Self {
        Launch::AttentionLatentNorm1280(door)
    }
}
impl From<attention::LatentWindow> for Launch {
    fn from(door: attention::LatentWindow) -> Self {
        Launch::AttentionLatentWindow(door)
    }
}
impl From<attention::LatentFew> for Launch {
    fn from(door: attention::LatentFew) -> Self {
        Launch::AttentionLatentFew(door)
    }
}
impl From<attention::LatentScores> for Launch {
    fn from(door: attention::LatentScores) -> Self {
        Launch::AttentionLatentScores(door)
    }
}
impl From<attention::LatentValues> for Launch {
    fn from(door: attention::LatentValues) -> Self {
        Launch::AttentionLatentValues(door)
    }
}
impl From<attention::LatentPublish> for Launch {
    fn from(door: attention::LatentPublish) -> Self {
        Launch::AttentionLatentPublish(door)
    }
}
impl From<attention::LatentClear> for Launch {
    fn from(door: attention::LatentClear) -> Self {
        Launch::AttentionLatentClear(door)
    }
}
impl From<attention::LatentHigh> for Launch {
    fn from(door: attention::LatentHigh) -> Self {
        Launch::AttentionLatentHigh(door)
    }
}
impl From<attention::LatentLow> for Launch {
    fn from(door: attention::LatentLow) -> Self {
        Launch::AttentionLatentLow(door)
    }
}
impl From<attention::LatentCounts> for Launch {
    fn from(door: attention::LatentCounts) -> Self {
        Launch::AttentionLatentCounts(door)
    }
}
impl From<attention::LatentPick> for Launch {
    fn from(door: attention::LatentPick) -> Self {
        Launch::AttentionLatentPick(door)
    }
}
impl From<attention::LatentPack> for Launch {
    fn from(door: attention::LatentPack) -> Self {
        Launch::AttentionLatentPack(door)
    }
}
impl From<attention::LatentPlace> for Launch {
    fn from(door: attention::LatentPlace) -> Self {
        Launch::AttentionLatentPlace(door)
    }
}
impl From<attention::LatentPush> for Launch {
    fn from(door: attention::LatentPush) -> Self {
        Launch::AttentionLatentPush(door)
    }
}
impl From<attention::LatentTake> for Launch {
    fn from(door: attention::LatentTake) -> Self {
        Launch::AttentionLatentTake(door)
    }
}
impl From<attention::LatentLong> for Launch {
    fn from(door: attention::LatentLong) -> Self {
        Launch::AttentionLatentLong(door)
    }
}
impl From<attention::LatentCut> for Launch {
    fn from(door: attention::LatentCut) -> Self {
        Launch::AttentionLatentCut(door)
    }
}
impl From<attention::LatentBlocks> for Launch {
    fn from(door: attention::LatentBlocks) -> Self {
        Launch::AttentionLatentBlocks(door)
    }
}
impl From<attention::LatentRefine> for Launch {
    fn from(door: attention::LatentRefine) -> Self {
        Launch::AttentionLatentRefine(door)
    }
}
impl From<attention::LatentFp8> for Launch {
    fn from(door: attention::LatentFp8) -> Self {
        Launch::AttentionLatentFp8(door)
    }
}
impl From<attention::LatentWindow32> for Launch {
    fn from(door: attention::LatentWindow32) -> Self {
        Launch::AttentionLatentWindow32(door)
    }
}
impl From<attention::LatentValues32> for Launch {
    fn from(door: attention::LatentValues32) -> Self {
        Launch::AttentionLatentValues32(door)
    }
}
impl From<attention::Latent> for Launch {
    fn from(door: attention::Latent) -> Self {
        Launch::AttentionLatent(door)
    }
}
impl From<attention::Compress> for Launch {
    fn from(door: attention::Compress) -> Self {
        Launch::AttentionCompress(door)
    }
}
impl From<attention::Select> for Launch {
    fn from(door: attention::Select) -> Self {
        Launch::AttentionSelect(door)
    }
}
impl From<attention::Attend> for Launch {
    fn from(door: attention::Attend) -> Self {
        Launch::AttentionAttend(door)
    }
}
impl From<attention::LatentFrame> for Launch {
    fn from(door: attention::LatentFrame) -> Self {
        Launch::AttentionLatentFrame(door)
    }
}
impl From<attention::LatentScan> for Launch {
    fn from(door: attention::LatentScan) -> Self {
        Launch::AttentionLatentScan(door)
    }
}
impl From<attention::LatentSum> for Launch {
    fn from(door: attention::LatentSum) -> Self {
        Launch::AttentionLatentSum(door)
    }
}
impl From<attention::LatentPost> for Launch {
    fn from(door: attention::LatentPost) -> Self {
        Launch::AttentionLatentPost(door)
    }
}
impl From<attention::LatentRemap> for Launch {
    fn from(door: attention::LatentRemap) -> Self {
        Launch::AttentionLatentRemap(door)
    }
}
impl From<attention::LatentMixed> for Launch {
    fn from(door: attention::LatentMixed) -> Self {
        Launch::AttentionLatentMixed(door)
    }
}
impl From<attention::EightMixed> for Launch {
    fn from(door: attention::EightMixed) -> Self {
        Launch::AttentionEightMixed(door)
    }
}
impl From<attention::EightNear> for Launch {
    fn from(door: attention::EightNear) -> Self {
        Launch::AttentionEightNear(door)
    }
}
impl From<attention::LatentAttend> for Launch {
    fn from(door: attention::LatentAttend) -> Self {
        Launch::AttentionLatentAttend(door)
    }
}
impl From<attention::LatentRaw> for Launch {
    fn from(door: attention::LatentRaw) -> Self {
        Launch::AttentionLatentRaw(door)
    }
}
impl From<attention::LatentClock> for Launch {
    fn from(door: attention::LatentClock) -> Self {
        Launch::AttentionLatentClock(door)
    }
}
impl From<attention::EightClock> for Launch {
    fn from(door: attention::EightClock) -> Self {
        Launch::AttentionEightClock(door)
    }
}
impl From<attention::LatentFinish> for Launch {
    fn from(door: attention::LatentFinish) -> Self {
        Launch::AttentionLatentFinish(door)
    }
}
impl From<attention::LatentSolo> for Launch {
    fn from(door: attention::LatentSolo) -> Self {
        Launch::AttentionLatentSolo(door)
    }
}
impl From<attention::LatentReset> for Launch {
    fn from(door: attention::LatentReset) -> Self {
        Launch::AttentionLatentReset(door)
    }
}
impl From<attention::LatentAppend> for Launch {
    fn from(door: attention::LatentAppend) -> Self {
        Launch::AttentionLatentAppend(door)
    }
}
impl From<attention::LatentSeekMixed> for Launch {
    fn from(door: attention::LatentSeekMixed) -> Self {
        Launch::AttentionLatentSeekMixed(door)
    }
}
impl From<attention::LatentIndexClock> for Launch {
    fn from(door: attention::LatentIndexClock) -> Self {
        Launch::AttentionLatentIndexClock(door)
    }
}
impl From<attention::EightIndexAsk> for Launch {
    fn from(door: attention::EightIndexAsk) -> Self {
        Launch::AttentionEightIndexAsk(door)
    }
}
impl From<attention::LatentShare> for Launch {
    fn from(door: attention::LatentShare) -> Self {
        Launch::AttentionLatentShare(door)
    }
}
impl From<attention::LatentShort> for Launch {
    fn from(door: attention::LatentShort) -> Self {
        Launch::AttentionLatentShort(door)
    }
}
impl From<attention::EightSeekMixed> for Launch {
    fn from(door: attention::EightSeekMixed) -> Self {
        Launch::AttentionEightSeekMixed(door)
    }
}
impl From<attention::EightOwn> for Launch {
    fn from(door: attention::EightOwn) -> Self {
        Launch::AttentionEightOwn(door)
    }
}
impl From<attention::EightShare> for Launch {
    fn from(door: attention::EightShare) -> Self {
        Launch::AttentionEightShare(door)
    }
}
impl From<attention::EightSend> for Launch {
    fn from(door: attention::EightSend) -> Self {
        Launch::AttentionEightSend(door)
    }
}
impl From<attention::EightContend> for Launch {
    fn from(door: attention::EightContend) -> Self {
        Launch::AttentionEightContend(door)
    }
}
impl From<attention::EightBest> for Launch {
    fn from(door: attention::EightBest) -> Self {
        Launch::AttentionEightBest(door)
    }
}
impl From<attention::EightWide> for Launch {
    fn from(door: attention::EightWide) -> Self {
        Launch::AttentionEightWide(door)
    }
}
impl From<attention::EightShort> for Launch {
    fn from(door: attention::EightShort) -> Self {
        Launch::AttentionEightShort(door)
    }
}
impl From<attention::LatentClockBoth> for Launch {
    fn from(door: attention::LatentClockBoth) -> Self {
        Launch::AttentionLatentClockBoth(door)
    }
}
impl From<attention::LatentCompressPair> for Launch {
    fn from(door: attention::LatentCompressPair) -> Self {
        Launch::AttentionLatentCompressPair(door)
    }
}
impl From<attention::LatentCompressSingle> for Launch {
    fn from(door: attention::LatentCompressSingle) -> Self {
        Launch::AttentionLatentCompressSingle(door)
    }
}
impl From<attention::EightCompressPair> for Launch {
    fn from(door: attention::EightCompressPair) -> Self {
        Launch::AttentionEightCompressPair(door)
    }
}
impl From<attention::EightCompressSingle> for Launch {
    fn from(door: attention::EightCompressSingle) -> Self {
        Launch::AttentionEightCompressSingle(door)
    }
}
impl From<attention::LatentPrompt8> for Launch {
    fn from(door: attention::LatentPrompt8) -> Self {
        Launch::AttentionLatentPrompt8(door)
    }
}
impl From<attention::LatentPrompt5> for Launch {
    fn from(door: attention::LatentPrompt5) -> Self {
        Launch::AttentionLatentPrompt5(door)
    }
}
impl From<attention::IndexedProject> for Launch {
    fn from(door: attention::IndexedProject) -> Self {
        Launch::AttentionIndexedProject(door)
    }
}
impl From<attention::IndexedPart> for Launch {
    fn from(door: attention::IndexedPart) -> Self {
        Launch::AttentionIndexedPart(door)
    }
}
impl From<attention::QwenHeads> for Launch {
    fn from(door: attention::QwenHeads) -> Self {
        Launch::AttentionQwenHeads(door)
    }
}
impl From<attention::QwenHeadsOne> for Launch {
    fn from(door: attention::QwenHeadsOne) -> Self {
        Launch::AttentionQwenHeadsOne(door)
    }
}
impl From<attention::QwenHeadsTwelveOne> for Launch {
    fn from(door: attention::QwenHeadsTwelveOne) -> Self {
        Launch::AttentionQwenHeadsTwelveOne(door)
    }
}
impl From<attention::QwenHeadsWideOne> for Launch {
    fn from(door: attention::QwenHeadsWideOne) -> Self {
        Launch::AttentionQwenHeadsWideOne(door)
    }
}
impl From<attention::QwenHeadsWideTwelveOne> for Launch {
    fn from(door: attention::QwenHeadsWideTwelveOne) -> Self {
        Launch::AttentionQwenHeadsWideTwelveOne(door)
    }
}
impl From<attention::LatentPromptSplit> for Launch {
    fn from(door: attention::LatentPromptSplit) -> Self {
        Launch::AttentionLatentPromptSplit(door)
    }
}
impl From<attention::LatentPromptRead> for Launch {
    fn from(door: attention::LatentPromptRead) -> Self {
        Launch::AttentionLatentPromptRead(door)
    }
}
impl From<attention::LatentPromptHot> for Launch {
    fn from(door: attention::LatentPromptHot) -> Self {
        Launch::AttentionLatentPromptHot(door)
    }
}
impl From<attention::LatentPromptKeys> for Launch {
    fn from(door: attention::LatentPromptKeys) -> Self {
        Launch::AttentionLatentPromptKeys(door)
    }
}
impl From<attention::LatentPromptPlace> for Launch {
    fn from(door: attention::LatentPromptPlace) -> Self {
        Launch::AttentionLatentPromptPlace(door)
    }
}
impl From<attention::LatentPromptSpread> for Launch {
    fn from(door: attention::LatentPromptSpread) -> Self {
        Launch::AttentionLatentPromptSpread(door)
    }
}
impl From<attention::LatentPromptScatter> for Launch {
    fn from(door: attention::LatentPromptScatter) -> Self {
        Launch::AttentionLatentPromptScatter(door)
    }
}
impl From<attention::LatentPromptMeet> for Launch {
    fn from(door: attention::LatentPromptMeet) -> Self {
        Launch::AttentionLatentPromptMeet(door)
    }
}
impl From<attention::LatentPromptProduct> for Launch {
    fn from(door: attention::LatentPromptProduct) -> Self {
        Launch::AttentionLatentPromptProduct(door)
    }
}
impl From<attention::LatentPromptOutput> for Launch {
    fn from(door: attention::LatentPromptOutput) -> Self {
        Launch::AttentionLatentPromptOutput(door)
    }
}
impl From<attention::LatentPromptDown> for Launch {
    fn from(door: attention::LatentPromptDown) -> Self {
        Launch::AttentionLatentPromptDown(door)
    }
}
impl From<attention::LatentPromptExpand> for Launch {
    fn from(door: attention::LatentPromptExpand) -> Self {
        Launch::AttentionLatentPromptExpand(door)
    }
}
impl From<attention::LatentPromptPush> for Launch {
    fn from(door: attention::LatentPromptPush) -> Self {
        Launch::AttentionLatentPromptPush(door)
    }
}
impl From<attention::LatentPromptTake> for Launch {
    fn from(door: attention::LatentPromptTake) -> Self {
        Launch::AttentionLatentPromptTake(door)
    }
}
impl From<attention::LatentPromptQueries> for Launch {
    fn from(door: attention::LatentPromptQueries) -> Self {
        Launch::AttentionLatentPromptQueries(door)
    }
}
impl From<attention::LatentPromptWeights> for Launch {
    fn from(door: attention::LatentPromptWeights) -> Self {
        Launch::AttentionLatentPromptWeights(door)
    }
}
impl From<attention::LatentPromptClock> for Launch {
    fn from(door: attention::LatentPromptClock) -> Self {
        Launch::AttentionLatentPromptClock(door)
    }
}
impl From<attention::QwenLongIndex> for Launch {
    fn from(door: attention::QwenLongIndex) -> Self {
        Launch::AttentionQwenLongIndex(door)
    }
}
impl From<attention::QwenLongInner> for Launch {
    fn from(door: attention::QwenLongInner) -> Self {
        Launch::AttentionQwenLongInner(door)
    }
}
impl From<attention::QwenLongIndexOne> for Launch {
    fn from(door: attention::QwenLongIndexOne) -> Self {
        Launch::AttentionQwenLongIndexOne(door)
    }
}
impl From<attention::InkTable> for Launch {
    fn from(door: attention::InkTable) -> Self {
        Launch::AttentionInkTable(door)
    }
}
impl From<attention::InkLocal> for Launch {
    fn from(door: attention::InkLocal) -> Self {
        Launch::AttentionInkLocal(door)
    }
}
impl From<attention::InkGlobal> for Launch {
    fn from(door: attention::InkGlobal) -> Self {
        Launch::AttentionInkGlobal(door)
    }
}
impl From<attention::RoundEight> for Launch {
    fn from(door: attention::RoundEight) -> Self {
        Launch::AttentionRoundEight(door)
    }
}
impl From<attention::RoundsEight> for Launch {
    fn from(door: attention::RoundsEight) -> Self {
        Launch::AttentionRoundsEight(door)
    }
}
impl From<attention::KeepEight> for Launch {
    fn from(door: attention::KeepEight) -> Self {
        Launch::AttentionKeepEight(door)
    }
}
impl From<attention::PromptEight> for Launch {
    fn from(door: attention::PromptEight) -> Self {
        Launch::AttentionPromptEight(door)
    }
}
impl From<draft::Tap> for Launch {
    fn from(door: draft::Tap) -> Self {
        Launch::DraftTap(door)
    }
}
impl From<draft::Follow> for Launch {
    fn from(door: draft::Follow) -> Self {
        Launch::DraftFollow(door)
    }
}
impl From<draft::Shift> for Launch {
    fn from(door: draft::Shift) -> Self {
        Launch::DraftShift(door)
    }
}
impl From<draft::Features> for Launch {
    fn from(door: draft::Features) -> Self {
        Launch::DraftFeatures(door)
    }
}
impl From<draft::Remember> for Launch {
    fn from(door: draft::Remember) -> Self {
        Launch::DraftRemember(door)
    }
}
impl From<draft::Begin> for Launch {
    fn from(door: draft::Begin) -> Self {
        Launch::DraftBegin(door)
    }
}
impl From<draft::ShiftEight> for Launch {
    fn from(door: draft::ShiftEight) -> Self {
        Launch::DraftShiftEight(door)
    }
}
impl From<draft::Project> for Launch {
    fn from(door: draft::Project) -> Self {
        Launch::DraftProject(door)
    }
}
impl From<draft::Filter> for Launch {
    fn from(door: draft::Filter) -> Self {
        Launch::DraftFilter(door)
    }
}
impl From<draft::Join> for Launch {
    fn from(door: draft::Join) -> Self {
        Launch::DraftJoin(door)
    }
}
impl From<draft::Product> for Launch {
    fn from(door: draft::Product) -> Self {
        Launch::DraftProduct(door)
    }
}
impl From<draft::Turn> for Launch {
    fn from(door: draft::Turn) -> Self {
        Launch::DraftTurn(door)
    }
}
impl From<draft::Look> for Launch {
    fn from(door: draft::Look) -> Self {
        Launch::DraftLook(door)
    }
}
impl From<draft::Collect> for Launch {
    fn from(door: draft::Collect) -> Self {
        Launch::DraftCollect(door)
    }
}
impl From<draft::Masks> for Launch {
    fn from(door: draft::Masks) -> Self {
        Launch::DraftMasks(door)
    }
}
impl From<draft::Lists> for Launch {
    fn from(door: draft::Lists) -> Self {
        Launch::DraftLists(door)
    }
}
impl From<draft::Rank> for Launch {
    fn from(door: draft::Rank) -> Self {
        Launch::DraftRank(door)
    }
}
impl From<draft::Edges> for Launch {
    fn from(door: draft::Edges) -> Self {
        Launch::DraftEdges(door)
    }
}
impl From<draft::Propose> for Launch {
    fn from(door: draft::Propose) -> Self {
        Launch::DraftPropose(door)
    }
}
impl From<draft::SizedTap> for Launch {
    fn from(door: draft::SizedTap) -> Self {
        Launch::DraftSizedTap(door)
    }
}
impl From<draft::SizedTapTen> for Launch {
    fn from(door: draft::SizedTapTen) -> Self {
        Launch::DraftSizedTapTen(door)
    }
}
impl From<draft::HalfFeatures> for Launch {
    fn from(door: draft::HalfFeatures) -> Self {
        Launch::DraftHalfFeatures(door)
    }
}
impl From<draft::HalfFeaturesTen> for Launch {
    fn from(door: draft::HalfFeaturesTen) -> Self {
        Launch::DraftHalfFeaturesTen(door)
    }
}
impl From<draft::SizedFilter> for Launch {
    fn from(door: draft::SizedFilter) -> Self {
        Launch::DraftSizedFilter(door)
    }
}
impl From<draft::SizedTurn> for Launch {
    fn from(door: draft::SizedTurn) -> Self {
        Launch::DraftSizedTurn(door)
    }
}
impl From<draft::SizedLists> for Launch {
    fn from(door: draft::SizedLists) -> Self {
        Launch::DraftSizedLists(door)
    }
}
impl From<draft::SizedRank> for Launch {
    fn from(door: draft::SizedRank) -> Self {
        Launch::DraftSizedRank(door)
    }
}
impl From<draft::SizedEdges> for Launch {
    fn from(door: draft::SizedEdges) -> Self {
        Launch::DraftSizedEdges(door)
    }
}
impl From<draft::Pair> for Launch {
    fn from(door: draft::Pair) -> Self {
        Launch::DraftPair(door)
    }
}
impl From<draft::Prior> for Launch {
    fn from(door: draft::Prior) -> Self {
        Launch::DraftPrior(door)
    }
}
impl From<draft::Branch> for Launch {
    fn from(door: draft::Branch) -> Self {
        Launch::DraftBranch(door)
    }
}
impl From<draft::Residual> for Launch {
    fn from(door: draft::Residual) -> Self {
        Launch::DraftResidual(door)
    }
}
impl From<draft::SparkVerify> for Launch {
    fn from(door: draft::SparkVerify) -> Self {
        Launch::DraftSparkVerify(door)
    }
}
impl From<draft::SparkVerifyFour> for Launch {
    fn from(door: draft::SparkVerifyFour) -> Self {
        Launch::DraftSparkVerifyFour(door)
    }
}
impl From<draft::SparkAttend> for Launch {
    fn from(door: draft::SparkAttend) -> Self {
        Launch::DraftSparkAttend(door)
    }
}
impl From<draft::SparkAttendMany> for Launch {
    fn from(door: draft::SparkAttendMany) -> Self {
        Launch::DraftSparkAttendMany(door)
    }
}
impl From<draft::SparkContext> for Launch {
    fn from(door: draft::SparkContext) -> Self {
        Launch::DraftSparkContext(door)
    }
}
impl From<draft::SparkContextMany> for Launch {
    fn from(door: draft::SparkContextMany) -> Self {
        Launch::DraftSparkContextMany(door)
    }
}
impl From<draft::SparkHead> for Launch {
    fn from(door: draft::SparkHead) -> Self {
        Launch::DraftSparkHead(door)
    }
}
impl From<draft::SparkChain> for Launch {
    fn from(door: draft::SparkChain) -> Self {
        Launch::DraftSparkChain(door)
    }
}
impl From<draft::SparkChainFour> for Launch {
    fn from(door: draft::SparkChainFour) -> Self {
        Launch::DraftSparkChainFour(door)
    }
}
impl From<draft::SparkChainFourMany> for Launch {
    fn from(door: draft::SparkChainFourMany) -> Self {
        Launch::DraftSparkChainFourMany(door)
    }
}
impl From<draft::SparkDraw> for Launch {
    fn from(door: draft::SparkDraw) -> Self {
        Launch::DraftSparkDraw(door)
    }
}
impl From<draft::SparkWeigh> for Launch {
    fn from(door: draft::SparkWeigh) -> Self {
        Launch::DraftSparkWeigh(door)
    }
}
impl From<draft::SparkLast> for Launch {
    fn from(door: draft::SparkLast) -> Self {
        Launch::DraftSparkLast(door)
    }
}
impl From<draft::SparkDrawFour> for Launch {
    fn from(door: draft::SparkDrawFour) -> Self {
        Launch::DraftSparkDrawFour(door)
    }
}
impl From<draft::SparkWeighFour> for Launch {
    fn from(door: draft::SparkWeighFour) -> Self {
        Launch::DraftSparkWeighFour(door)
    }
}
impl From<draft::SparkLastFour> for Launch {
    fn from(door: draft::SparkLastFour) -> Self {
        Launch::DraftSparkLastFour(door)
    }
}
impl From<draft::SparkOpen> for Launch {
    fn from(door: draft::SparkOpen) -> Self {
        Launch::DraftSparkOpen(door)
    }
}
impl From<draft::SparkOpenMany> for Launch {
    fn from(door: draft::SparkOpenMany) -> Self {
        Launch::DraftSparkOpenMany(door)
    }
}
impl From<draft::SparkUp> for Launch {
    fn from(door: draft::SparkUp) -> Self {
        Launch::DraftSparkUp(door)
    }
}
impl From<draft::SparkUpMany> for Launch {
    fn from(door: draft::SparkUpMany) -> Self {
        Launch::DraftSparkUpMany(door)
    }
}
impl From<draft::SparkDown> for Launch {
    fn from(door: draft::SparkDown) -> Self {
        Launch::DraftSparkDown(door)
    }
}
impl From<draft::SparkDownMany> for Launch {
    fn from(door: draft::SparkDownMany) -> Self {
        Launch::DraftSparkDownMany(door)
    }
}
impl From<draft::SparkSettle> for Launch {
    fn from(door: draft::SparkSettle) -> Self {
        Launch::DraftSparkSettle(door)
    }
}
impl From<draft::SparkSettleMany> for Launch {
    fn from(door: draft::SparkSettleMany) -> Self {
        Launch::DraftSparkSettleMany(door)
    }
}
impl From<draft::Verify> for Launch {
    fn from(door: draft::Verify) -> Self {
        Launch::DraftVerify(door)
    }
}
impl From<draft::Context> for Launch {
    fn from(door: draft::Context) -> Self {
        Launch::DraftContext(door)
    }
}
impl From<draft::Markov> for Launch {
    fn from(door: draft::Markov) -> Self {
        Launch::DraftMarkov(door)
    }
}
impl From<draft::QwenHead> for Launch {
    fn from(door: draft::QwenHead) -> Self {
        Launch::DraftQwenHead(door)
    }
}
impl From<draft::QwenHistory> for Launch {
    fn from(door: draft::QwenHistory) -> Self {
        Launch::DraftQwenHistory(door)
    }
}
impl From<draft::DenseSeed> for Launch {
    fn from(door: draft::DenseSeed) -> Self {
        Launch::DraftDenseSeed(door)
    }
}
impl From<draft::DenseJoin> for Launch {
    fn from(door: draft::DenseJoin) -> Self {
        Launch::DraftDenseJoin(door)
    }
}
impl From<draft::DenseKeep> for Launch {
    fn from(door: draft::DenseKeep) -> Self {
        Launch::DraftDenseKeep(door)
    }
}
impl From<draft::DenseKeepFour> for Launch {
    fn from(door: draft::DenseKeepFour) -> Self {
        Launch::DraftDenseKeepFour(door)
    }
}
impl From<draft::Causal> for Launch {
    fn from(door: draft::Causal) -> Self {
        Launch::DraftCausal(door)
    }
}
impl From<draft::QwenPast> for Launch {
    fn from(door: draft::QwenPast) -> Self {
        Launch::DraftQwenPast(door)
    }
}
impl From<draft::QwenPastOne> for Launch {
    fn from(door: draft::QwenPastOne) -> Self {
        Launch::DraftQwenPastOne(door)
    }
}
impl From<draft::QwenPastTen> for Launch {
    fn from(door: draft::QwenPastTen) -> Self {
        Launch::DraftQwenPastTen(door)
    }
}
impl From<draft::QwenPastTenOne> for Launch {
    fn from(door: draft::QwenPastTenOne) -> Self {
        Launch::DraftQwenPastTenOne(door)
    }
}
impl From<draft::QwenBlock> for Launch {
    fn from(door: draft::QwenBlock) -> Self {
        Launch::DraftQwenBlock(door)
    }
}
impl From<draft::QwenBlockOne> for Launch {
    fn from(door: draft::QwenBlockOne) -> Self {
        Launch::DraftQwenBlockOne(door)
    }
}
impl From<draft::QwenBlockFour> for Launch {
    fn from(door: draft::QwenBlockFour) -> Self {
        Launch::DraftQwenBlockFour(door)
    }
}
impl From<draft::QwenBlockFourOne> for Launch {
    fn from(door: draft::QwenBlockFourOne) -> Self {
        Launch::DraftQwenBlockFourOne(door)
    }
}
impl From<draft::QwenRings> for Launch {
    fn from(door: draft::QwenRings) -> Self {
        Launch::DraftQwenRings(door)
    }
}
impl From<draft::Chain> for Launch {
    fn from(door: draft::Chain) -> Self {
        Launch::DraftChain(door)
    }
}
impl From<draft::SparkStamp> for Launch {
    fn from(door: draft::SparkStamp) -> Self {
        Launch::DraftSparkStamp(door)
    }
}
impl From<draft::SparkConfirm> for Launch {
    fn from(door: draft::SparkConfirm) -> Self {
        Launch::DraftSparkConfirm(door)
    }
}
impl From<draft::SparkConfirmWide> for Launch {
    fn from(door: draft::SparkConfirmWide) -> Self {
        Launch::DraftSparkConfirmWide(door)
    }
}
impl From<draft::SparkFlat> for Launch {
    fn from(door: draft::SparkFlat) -> Self {
        Launch::DraftSparkFlat(door)
    }
}
impl From<draft::SparkNote> for Launch {
    fn from(door: draft::SparkNote) -> Self {
        Launch::DraftSparkNote(door)
    }
}
impl From<draft::SparkLogits> for Launch {
    fn from(door: draft::SparkLogits) -> Self {
        Launch::DraftSparkLogits(door)
    }
}
impl From<draft::SparkPanel> for Launch {
    fn from(door: draft::SparkPanel) -> Self {
        Launch::DraftSparkPanel(door)
    }
}
impl From<draft::SparkScan> for Launch {
    fn from(door: draft::SparkScan) -> Self {
        Launch::DraftSparkScan(door)
    }
}
impl From<draft::SparkSift> for Launch {
    fn from(door: draft::SparkSift) -> Self {
        Launch::DraftSparkSift(door)
    }
}
impl From<draft::SparkFlatHead> for Launch {
    fn from(door: draft::SparkFlatHead) -> Self {
        Launch::DraftSparkFlatHead(door)
    }
}
impl From<draft::SparkFlatHeadMulti> for Launch {
    fn from(door: draft::SparkFlatHeadMulti) -> Self {
        Launch::DraftSparkFlatHeadMulti(door)
    }
}
impl From<draft::SparkScanMany> for Launch {
    fn from(door: draft::SparkScanMany) -> Self {
        Launch::DraftSparkScanMany(door)
    }
}
impl From<draft::SparkChainHeadMulti> for Launch {
    fn from(door: draft::SparkChainHeadMulti) -> Self {
        Launch::DraftSparkChainHeadMulti(door)
    }
}
impl From<draft::SparkSiftConfirm> for Launch {
    fn from(door: draft::SparkSiftConfirm) -> Self {
        Launch::DraftSparkSiftConfirm(door)
    }
}
impl From<draft::SparkSiftConfirmMany> for Launch {
    fn from(door: draft::SparkSiftConfirmMany) -> Self {
        Launch::DraftSparkSiftConfirmMany(door)
    }
}
impl From<draft::NanoKeys> for Launch {
    fn from(door: draft::NanoKeys) -> Self {
        Launch::DraftNanoKeys(door)
    }
}
impl From<draft::NanoSearch> for Launch {
    fn from(door: draft::NanoSearch) -> Self {
        Launch::DraftNanoSearch(door)
    }
}
impl From<draft::QwenScreen> for Launch {
    fn from(door: draft::QwenScreen) -> Self {
        Launch::DraftQwenScreen(door)
    }
}
impl From<draft::QwenJoin> for Launch {
    fn from(door: draft::QwenJoin) -> Self {
        Launch::DraftQwenJoin(door)
    }
}
impl From<draft::QwenPick> for Launch {
    fn from(door: draft::QwenPick) -> Self {
        Launch::DraftQwenPick(door)
    }
}
impl From<draft::QwenPickOne> for Launch {
    fn from(door: draft::QwenPickOne) -> Self {
        Launch::DraftQwenPickOne(door)
    }
}
impl From<draft::BeginHalf> for Launch {
    fn from(door: draft::BeginHalf) -> Self {
        Launch::DraftBeginHalf(door)
    }
}
impl From<draw::Tiles> for Launch {
    fn from(door: draw::Tiles) -> Self {
        Launch::DrawTiles(door)
    }
}
impl From<draw::Choose> for Launch {
    fn from(door: draw::Choose) -> Self {
        Launch::DrawChoose(door)
    }
}
impl From<draw::Pick> for Launch {
    fn from(door: draw::Pick) -> Self {
        Launch::DrawPick(door)
    }
}
impl From<draw::Adjust> for Launch {
    fn from(door: draw::Adjust) -> Self {
        Launch::DrawAdjust(door)
    }
}
impl From<draw::Mask> for Launch {
    fn from(door: draw::Mask) -> Self {
        Launch::DrawMask(door)
    }
}
impl From<draw::Logprobs> for Launch {
    fn from(door: draw::Logprobs) -> Self {
        Launch::DrawLogprobs(door)
    }
}
impl From<experts::Route> for Launch {
    fn from(door: experts::Route) -> Self {
        Launch::ExpertsRoute(door)
    }
}
impl From<experts::Skinny> for Launch {
    fn from(door: experts::Skinny) -> Self {
        Launch::ExpertsSkinny(door)
    }
}
impl From<experts::Shared> for Launch {
    fn from(door: experts::Shared) -> Self {
        Launch::ExpertsShared(door)
    }
}
impl From<experts::Direct> for Launch {
    fn from(door: experts::Direct) -> Self {
        Launch::ExpertsDirect(door)
    }
}
impl From<experts::Squared> for Launch {
    fn from(door: experts::Squared) -> Self {
        Launch::ExpertsSquared(door)
    }
}
impl From<experts::NanoReadJoin> for Launch {
    fn from(door: experts::NanoReadJoin) -> Self {
        Launch::ExpertsNanoReadJoin(door)
    }
}
impl From<experts::NanoReadTail> for Launch {
    fn from(door: experts::NanoReadTail) -> Self {
        Launch::ExpertsNanoReadTail(door)
    }
}
impl From<experts::NanoReadDown> for Launch {
    fn from(door: experts::NanoReadDown) -> Self {
        Launch::ExpertsNanoReadDown(door)
    }
}
impl From<experts::NanoReadLinear> for Launch {
    fn from(door: experts::NanoReadLinear) -> Self {
        Launch::ExpertsNanoReadLinear(door)
    }
}
impl From<experts::NanoReadRouter> for Launch {
    fn from(door: experts::NanoReadRouter) -> Self {
        Launch::ExpertsNanoReadRouter(door)
    }
}
impl From<experts::ChooseTen> for Launch {
    fn from(door: experts::ChooseTen) -> Self {
        Launch::ExpertsChooseTen(door)
    }
}
impl From<experts::Latent> for Launch {
    fn from(door: experts::Latent) -> Self {
        Launch::ExpertsLatent(door)
    }
}
impl From<experts::NanoReadBeside> for Launch {
    fn from(door: experts::NanoReadBeside) -> Self {
        Launch::ExpertsNanoReadBeside(door)
    }
}
impl From<experts::NanoPassMix> for Launch {
    fn from(door: experts::NanoPassMix) -> Self {
        Launch::ExpertsNanoPassMix(door)
    }
}
impl From<experts::NanoRead> for Launch {
    fn from(door: experts::NanoRead) -> Self {
        Launch::ExpertsNanoRead(door)
    }
}
impl From<experts::RankSlots> for Launch {
    fn from(door: experts::RankSlots) -> Self {
        Launch::ExpertsRankSlots(door)
    }
}
impl From<experts::Bank> for Launch {
    fn from(door: experts::Bank) -> Self {
        Launch::ExpertsBank(door)
    }
}
impl From<experts::SixMoe> for Launch {
    fn from(door: experts::SixMoe) -> Self {
        Launch::ExpertsSixMoe(door)
    }
}
impl From<experts::SixBalance> for Launch {
    fn from(door: experts::SixBalance) -> Self {
        Launch::ExpertsSixBalance(door)
    }
}
impl From<experts::EightMoe> for Launch {
    fn from(door: experts::EightMoe) -> Self {
        Launch::ExpertsEightMoe(door)
    }
}
impl From<experts::EightBalance> for Launch {
    fn from(door: experts::EightBalance) -> Self {
        Launch::ExpertsEightBalance(door)
    }
}
impl From<experts::FlashRead> for Launch {
    fn from(door: experts::FlashRead) -> Self {
        Launch::ExpertsFlashRead(door)
    }
}
impl From<experts::FlashThird> for Launch {
    fn from(door: experts::FlashThird) -> Self {
        Launch::ExpertsFlashThird(door)
    }
}
impl From<experts::FlashAct> for Launch {
    fn from(door: experts::FlashAct) -> Self {
        Launch::ExpertsFlashAct(door)
    }
}
impl From<experts::FlashJoin> for Launch {
    fn from(door: experts::FlashJoin) -> Self {
        Launch::ExpertsFlashJoin(door)
    }
}
impl From<experts::FlashJoinPost> for Launch {
    fn from(door: experts::FlashJoinPost) -> Self {
        Launch::ExpertsFlashJoinPost(door)
    }
}
impl From<experts::QwenRoute> for Launch {
    fn from(door: experts::QwenRoute) -> Self {
        Launch::ExpertsQwenRoute(door)
    }
}
impl From<experts::QwenSend> for Launch {
    fn from(door: experts::QwenSend) -> Self {
        Launch::ExpertsQwenSend(door)
    }
}
impl From<experts::QwenMoe> for Launch {
    fn from(door: experts::QwenMoe) -> Self {
        Launch::ExpertsQwenMoe(door)
    }
}
impl From<experts::QwenMoeOne> for Launch {
    fn from(door: experts::QwenMoeOne) -> Self {
        Launch::ExpertsQwenMoeOne(door)
    }
}
impl From<experts::QwenMoeTwelveOne> for Launch {
    fn from(door: experts::QwenMoeTwelveOne) -> Self {
        Launch::ExpertsQwenMoeTwelveOne(door)
    }
}
impl From<experts::QwenWideOne> for Launch {
    fn from(door: experts::QwenWideOne) -> Self {
        Launch::ExpertsQwenWideOne(door)
    }
}
impl From<experts::QwenWideTwelveOne> for Launch {
    fn from(door: experts::QwenWideTwelveOne) -> Self {
        Launch::ExpertsQwenWideTwelveOne(door)
    }
}
impl From<experts::QwenPostOne> for Launch {
    fn from(door: experts::QwenPostOne) -> Self {
        Launch::ExpertsQwenPostOne(door)
    }
}
impl From<experts::FlashLogits> for Launch {
    fn from(door: experts::FlashLogits) -> Self {
        Launch::ExpertsFlashLogits(door)
    }
}
impl From<experts::FlashChoose> for Launch {
    fn from(door: experts::FlashChoose) -> Self {
        Launch::ExpertsFlashChoose(door)
    }
}
impl From<experts::QwenLongRoute> for Launch {
    fn from(door: experts::QwenLongRoute) -> Self {
        Launch::ExpertsQwenLongRoute(door)
    }
}
impl From<experts::QwenRows> for Launch {
    fn from(door: experts::QwenRows) -> Self {
        Launch::ExpertsQwenRows(door)
    }
}
impl From<experts::QwenRowsOne> for Launch {
    fn from(door: experts::QwenRowsOne) -> Self {
        Launch::ExpertsQwenRowsOne(door)
    }
}
impl From<experts::QwenSharedOne> for Launch {
    fn from(door: experts::QwenSharedOne) -> Self {
        Launch::ExpertsQwenSharedOne(door)
    }
}
impl From<experts::QwenShortGate> for Launch {
    fn from(door: experts::QwenShortGate) -> Self {
        Launch::ExpertsQwenShortGate(door)
    }
}
impl From<experts::PlacedSix> for Launch {
    fn from(door: experts::PlacedSix) -> Self {
        Launch::ExpertsPlacedSix(door)
    }
}
impl From<experts::PlacedRead> for Launch {
    fn from(door: experts::PlacedRead) -> Self {
        Launch::ExpertsPlacedRead(door)
    }
}
impl From<experts::Keep> for Launch {
    fn from(door: experts::Keep) -> Self {
        Launch::ExpertsKeep(door)
    }
}
impl From<experts::KeepSix> for Launch {
    fn from(door: experts::KeepSix) -> Self {
        Launch::ExpertsKeepSix(door)
    }
}
impl From<experts::Forget> for Launch {
    fn from(door: experts::Forget) -> Self {
        Launch::ExpertsForget(door)
    }
}
impl From<experts::TimeRead> for Launch {
    fn from(door: experts::TimeRead) -> Self {
        Launch::ExpertsTimeRead(door)
    }
}
impl From<experts::SplitRead> for Launch {
    fn from(door: experts::SplitRead) -> Self {
        Launch::ExpertsSplitRead(door)
    }
}
impl From<experts::PrefetchRead> for Launch {
    fn from(door: experts::PrefetchRead) -> Self {
        Launch::ExpertsPrefetchRead(door)
    }
}
impl From<experts::SplitSweep> for Launch {
    fn from(door: experts::SplitSweep) -> Self {
        Launch::ExpertsSplitSweep(door)
    }
}
impl From<experts::SweepSend> for Launch {
    fn from(door: experts::SweepSend) -> Self {
        Launch::ExpertsSweepSend(door)
    }
}
impl From<experts::SweepSum> for Launch {
    fn from(door: experts::SweepSum) -> Self {
        Launch::ExpertsSweepSum(door)
    }
}
impl From<experts::BankChoose> for Launch {
    fn from(door: experts::BankChoose) -> Self {
        Launch::ExpertsBankChoose(door)
    }
}
impl From<experts::Refill> for Launch {
    fn from(door: experts::Refill) -> Self {
        Launch::ExpertsRefill(door)
    }
}
impl From<experts::BankBring> for Launch {
    fn from(door: experts::BankBring) -> Self {
        Launch::ExpertsBankBring(door)
    }
}
impl From<experts::BankRest> for Launch {
    fn from(door: experts::BankRest) -> Self {
        Launch::ExpertsBankRest(door)
    }
}
impl From<experts::BankGate> for Launch {
    fn from(door: experts::BankGate) -> Self {
        Launch::ExpertsBankGate(door)
    }
}
impl From<experts::BankDown> for Launch {
    fn from(door: experts::BankDown) -> Self {
        Launch::ExpertsBankDown(door)
    }
}
impl From<experts::BankKeep> for Launch {
    fn from(door: experts::BankKeep) -> Self {
        Launch::ExpertsBankKeep(door)
    }
}
impl From<experts::SweepPost> for Launch {
    fn from(door: experts::SweepPost) -> Self {
        Launch::ExpertsSweepPost(door)
    }
}
impl From<experts::HostSix> for Launch {
    fn from(door: experts::HostSix) -> Self {
        Launch::ExpertsHostSix(door)
    }
}
impl From<experts::HostPost> for Launch {
    fn from(door: experts::HostPost) -> Self {
        Launch::ExpertsHostPost(door)
    }
}
impl From<experts::HostSum> for Launch {
    fn from(door: experts::HostSum) -> Self {
        Launch::ExpertsHostSum(door)
    }
}
impl From<experts::Exl3Read> for Launch {
    fn from(door: experts::Exl3Read) -> Self {
        Launch::ExpertsExl3Read(door)
    }
}
impl From<experts::MixedRead> for Launch {
    fn from(door: experts::MixedRead) -> Self {
        Launch::ExpertsMixedRead(door)
    }
}
impl From<experts::CrewSix> for Launch {
    fn from(door: experts::CrewSix) -> Self {
        Launch::ExpertsCrewSix(door)
    }
}
impl From<experts::CrewEight> for Launch {
    fn from(door: experts::CrewEight) -> Self {
        Launch::ExpertsCrewEight(door)
    }
}
impl From<head::Capped> for Launch {
    fn from(door: head::Capped) -> Self {
        Launch::HeadCapped(door)
    }
}
impl From<head::GreedyHalf> for Launch {
    fn from(door: head::GreedyHalf) -> Self {
        Launch::HeadGreedyHalf(door)
    }
}
impl From<head::Shortlist> for Launch {
    fn from(door: head::Shortlist) -> Self {
        Launch::HeadShortlist(door)
    }
}
impl From<head::Guess> for Launch {
    fn from(door: head::Guess) -> Self {
        Launch::HeadGuess(door)
    }
}
impl From<head::Winner> for Launch {
    fn from(door: head::Winner) -> Self {
        Launch::HeadWinner(door)
    }
}
impl From<head::Scan> for Launch {
    fn from(door: head::Scan) -> Self {
        Launch::HeadScan(door)
    }
}
impl From<head::NanoSift> for Launch {
    fn from(door: head::NanoSift) -> Self {
        Launch::HeadNanoSift(door)
    }
}
impl From<head::QwenSift> for Launch {
    fn from(door: head::QwenSift) -> Self {
        Launch::HeadQwenSift(door)
    }
}
impl From<head::QwenSiftOne> for Launch {
    fn from(door: head::QwenSiftOne) -> Self {
        Launch::HeadQwenSiftOne(door)
    }
}
impl From<head::QwenSiftWideOne> for Launch {
    fn from(door: head::QwenSiftWideOne) -> Self {
        Launch::HeadQwenSiftWideOne(door)
    }
}
impl From<links::Attend> for Launch {
    fn from(door: links::Attend) -> Self {
        Launch::LinksAttend(door)
    }
}
impl From<links::Sum> for Launch {
    fn from(door: links::Sum) -> Self {
        Launch::LinksSum(door)
    }
}
impl From<links::SumRows> for Launch {
    fn from(door: links::SumRows) -> Self {
        Launch::LinksSumRows(door)
    }
}
impl From<links::SumPosted> for Launch {
    fn from(door: links::SumPosted) -> Self {
        Launch::LinksSumPosted(door)
    }
}
impl From<links::Sandwich> for Launch {
    fn from(door: links::Sandwich) -> Self {
        Launch::LinksSandwich(door)
    }
}
impl From<links::Finish> for Launch {
    fn from(door: links::Finish) -> Self {
        Launch::LinksFinish(door)
    }
}
impl From<links::Keep> for Launch {
    fn from(door: links::Keep) -> Self {
        Launch::LinksKeep(door)
    }
}
impl From<links::Inlet> for Launch {
    fn from(door: links::Inlet) -> Self {
        Launch::LinksInlet(door)
    }
}
impl From<links::Outlet> for Launch {
    fn from(door: links::Outlet) -> Self {
        Launch::LinksOutlet(door)
    }
}
impl From<links::Best> for Launch {
    fn from(door: links::Best) -> Self {
        Launch::LinksBest(door)
    }
}
impl From<links::Tiles> for Launch {
    fn from(door: links::Tiles) -> Self {
        Launch::LinksTiles(door)
    }
}
impl From<links::Scores> for Launch {
    fn from(door: links::Scores) -> Self {
        Launch::LinksScores(door)
    }
}
impl From<links::Table> for Launch {
    fn from(door: links::Table) -> Self {
        Launch::LinksTable(door)
    }
}
impl From<links::Shift> for Launch {
    fn from(door: links::Shift) -> Self {
        Launch::LinksShift(door)
    }
}
impl From<links::Remember> for Launch {
    fn from(door: links::Remember) -> Self {
        Launch::LinksRemember(door)
    }
}
impl From<links::Look> for Launch {
    fn from(door: links::Look) -> Self {
        Launch::LinksLook(door)
    }
}
impl From<links::Rank> for Launch {
    fn from(door: links::Rank) -> Self {
        Launch::LinksRank(door)
    }
}
impl From<links::Propose> for Launch {
    fn from(door: links::Propose) -> Self {
        Launch::LinksPropose(door)
    }
}
impl From<links::Stage> for Launch {
    fn from(door: links::Stage) -> Self {
        Launch::LinksStage(door)
    }
}
impl From<links::Receipt> for Launch {
    fn from(door: links::Receipt) -> Self {
        Launch::LinksReceipt(door)
    }
}
impl From<links::StageEight> for Launch {
    fn from(door: links::StageEight) -> Self {
        Launch::LinksStageEight(door)
    }
}
impl From<links::ReceiptMulti> for Launch {
    fn from(door: links::ReceiptMulti) -> Self {
        Launch::LinksReceiptMulti(door)
    }
}
impl From<links::Deal> for Launch {
    fn from(door: links::Deal) -> Self {
        Launch::LinksDeal(door)
    }
}
impl From<links::Own> for Launch {
    fn from(door: links::Own) -> Self {
        Launch::LinksOwn(door)
    }
}
impl From<links::Spread> for Launch {
    fn from(door: links::Spread) -> Self {
        Launch::LinksSpread(door)
    }
}
impl From<links::Tap> for Launch {
    fn from(door: links::Tap) -> Self {
        Launch::LinksTap(door)
    }
}
impl From<links::Features> for Launch {
    fn from(door: links::Features) -> Self {
        Launch::LinksFeatures(door)
    }
}
impl From<links::QwenSum> for Launch {
    fn from(door: links::QwenSum) -> Self {
        Launch::LinksQwenSum(door)
    }
}
impl From<links::QwenBest> for Launch {
    fn from(door: links::QwenBest) -> Self {
        Launch::LinksQwenBest(door)
    }
}
impl From<links::QwenScores> for Launch {
    fn from(door: links::QwenScores) -> Self {
        Launch::LinksQwenScores(door)
    }
}
impl From<links::NanoWide> for Launch {
    fn from(door: links::NanoWide) -> Self {
        Launch::LinksNanoWide(door)
    }
}
impl From<links::NanoLatent> for Launch {
    fn from(door: links::NanoLatent) -> Self {
        Launch::LinksNanoLatent(door)
    }
}
impl From<links::Carry> for Launch {
    fn from(door: links::Carry) -> Self {
        Launch::LinksCarry(door)
    }
}
impl From<links::SixSettle> for Launch {
    fn from(door: links::SixSettle) -> Self {
        Launch::LinksSixSettle(door)
    }
}
impl From<links::HostSettle> for Launch {
    fn from(door: links::HostSettle) -> Self {
        Launch::LinksHostSettle(door)
    }
}
impl From<links::SixGather> for Launch {
    fn from(door: links::SixGather) -> Self {
        Launch::LinksSixGather(door)
    }
}
impl From<links::SixSettleTap> for Launch {
    fn from(door: links::SixSettleTap) -> Self {
        Launch::LinksSixSettleTap(door)
    }
}
impl From<links::HostSettleTap> for Launch {
    fn from(door: links::HostSettleTap) -> Self {
        Launch::LinksHostSettleTap(door)
    }
}
impl From<links::EightSettle> for Launch {
    fn from(door: links::EightSettle) -> Self {
        Launch::LinksEightSettle(door)
    }
}
impl From<links::EightSettleTap> for Launch {
    fn from(door: links::EightSettleTap) -> Self {
        Launch::LinksEightSettleTap(door)
    }
}
impl From<links::EightGather> for Launch {
    fn from(door: links::EightGather) -> Self {
        Launch::LinksEightGather(door)
    }
}
impl From<links::QwenOut> for Launch {
    fn from(door: links::QwenOut) -> Self {
        Launch::LinksQwenOut(door)
    }
}
impl From<links::Shuttle> for Launch {
    fn from(door: links::Shuttle) -> Self {
        Launch::LinksShuttle(door)
    }
}
impl From<links::QwenLongOut> for Launch {
    fn from(door: links::QwenLongOut) -> Self {
        Launch::LinksQwenLongOut(door)
    }
}
impl From<links::QwenLongSend> for Launch {
    fn from(door: links::QwenLongSend) -> Self {
        Launch::LinksQwenLongSend(door)
    }
}
impl From<links::QwenLongGather> for Launch {
    fn from(door: links::QwenLongGather) -> Self {
        Launch::LinksQwenLongGather(door)
    }
}
impl From<links::QwenLongReduce> for Launch {
    fn from(door: links::QwenLongReduce) -> Self {
        Launch::LinksQwenLongReduce(door)
    }
}
impl From<links::QwenShareHeads> for Launch {
    fn from(door: links::QwenShareHeads) -> Self {
        Launch::LinksQwenShareHeads(door)
    }
}
impl From<links::QwenOwnHeads> for Launch {
    fn from(door: links::QwenOwnHeads) -> Self {
        Launch::LinksQwenOwnHeads(door)
    }
}
impl From<links::QwenShareExperts> for Launch {
    fn from(door: links::QwenShareExperts) -> Self {
        Launch::LinksQwenShareExperts(door)
    }
}
impl From<links::QwenLongMix> for Launch {
    fn from(door: links::QwenLongMix) -> Self {
        Launch::LinksQwenLongMix(door)
    }
}
impl From<links::QwenFirstMix> for Launch {
    fn from(door: links::QwenFirstMix) -> Self {
        Launch::LinksQwenFirstMix(door)
    }
}
impl From<links::QwenDelta> for Launch {
    fn from(door: links::QwenDelta) -> Self {
        Launch::LinksQwenDelta(door)
    }
}
impl From<links::QwenIndexed> for Launch {
    fn from(door: links::QwenIndexed) -> Self {
        Launch::LinksQwenIndexed(door)
    }
}
impl From<links::QwenPackedOut> for Launch {
    fn from(door: links::QwenPackedOut) -> Self {
        Launch::LinksQwenPackedOut(door)
    }
}
impl From<links::QwenPick> for Launch {
    fn from(door: links::QwenPick) -> Self {
        Launch::LinksQwenPick(door)
    }
}
impl From<links::QwenLexicalGather> for Launch {
    fn from(door: links::QwenLexicalGather) -> Self {
        Launch::LinksQwenLexicalGather(door)
    }
}
impl From<links::QwenRank> for Launch {
    fn from(door: links::QwenRank) -> Self {
        Launch::LinksQwenRank(door)
    }
}
impl From<links::QwenProject> for Launch {
    fn from(door: links::QwenProject) -> Self {
        Launch::LinksQwenProject(door)
    }
}
impl From<links::InkMix> for Launch {
    fn from(door: links::InkMix) -> Self {
        Launch::LinksInkMix(door)
    }
}
impl From<links::InkExit16> for Launch {
    fn from(door: links::InkExit16) -> Self {
        Launch::LinksInkExit16(door)
    }
}
impl From<links::InkExit32> for Launch {
    fn from(door: links::InkExit32) -> Self {
        Launch::LinksInkExit32(door)
    }
}
impl From<links::InkExit47> for Launch {
    fn from(door: links::InkExit47) -> Self {
        Launch::LinksInkExit47(door)
    }
}
impl From<links::Twelve> for Launch {
    fn from(door: links::Twelve) -> Self {
        Launch::LinksTwelve(door)
    }
}
impl From<links::AttendEight> for Launch {
    fn from(door: links::AttendEight) -> Self {
        Launch::LinksAttendEight(door)
    }
}
impl From<multiply::Plain> for Launch {
    fn from(door: multiply::Plain) -> Self {
        Launch::MultiplyPlain(door)
    }
}
impl From<multiply::Split> for Launch {
    fn from(door: multiply::Split) -> Self {
        Launch::MultiplySplit(door)
    }
}
impl From<multiply::Silu> for Launch {
    fn from(door: multiply::Silu) -> Self {
        Launch::MultiplySilu(door)
    }
}
impl From<multiply::TallPlain> for Launch {
    fn from(door: multiply::TallPlain) -> Self {
        Launch::MultiplyTallPlain(door)
    }
}
impl From<multiply::TallSplit> for Launch {
    fn from(door: multiply::TallSplit) -> Self {
        Launch::MultiplyTallSplit(door)
    }
}
impl From<multiply::TallSilu> for Launch {
    fn from(door: multiply::TallSilu) -> Self {
        Launch::MultiplyTallSilu(door)
    }
}
impl From<multiply::LtPlain> for Launch {
    fn from(door: multiply::LtPlain) -> Self {
        Launch::MultiplyLtPlain(door)
    }
}
impl From<multiply::LtSplit> for Launch {
    fn from(door: multiply::LtSplit) -> Self {
        Launch::MultiplyLtSplit(door)
    }
}
impl From<multiply::LtSilu> for Launch {
    fn from(door: multiply::LtSilu) -> Self {
        Launch::MultiplyLtSilu(door)
    }
}
impl From<multiply::TallTaps> for Launch {
    fn from(door: multiply::TallTaps) -> Self {
        Launch::MultiplyTallTaps(door)
    }
}
impl From<multiply::NanoPanel> for Launch {
    fn from(door: multiply::NanoPanel) -> Self {
        Launch::MultiplyNanoPanel(door)
    }
}
impl From<multiply::HalfRows> for Launch {
    fn from(door: multiply::HalfRows) -> Self {
        Launch::MultiplyHalfRows(door)
    }
}
impl From<multiply::Qpn8> for Launch {
    fn from(door: multiply::Qpn8) -> Self {
        Launch::MultiplyQpn8(door)
    }
}
impl From<multiply::InkOpenLocal> for Launch {
    fn from(door: multiply::InkOpenLocal) -> Self {
        Launch::MultiplyInkOpenLocal(door)
    }
}
impl From<multiply::InkOpenGlobal> for Launch {
    fn from(door: multiply::InkOpenGlobal) -> Self {
        Launch::MultiplyInkOpenGlobal(door)
    }
}
impl From<multiply::InkOpenOut> for Launch {
    fn from(door: multiply::InkOpenOut) -> Self {
        Launch::MultiplyInkOpenOut(door)
    }
}
impl From<multiply::InkWide> for Launch {
    fn from(door: multiply::InkWide) -> Self {
        Launch::MultiplyInkWide(door)
    }
}
impl From<multiply::TwelvePlain> for Launch {
    fn from(door: multiply::TwelvePlain) -> Self {
        Launch::MultiplyTwelvePlain(door)
    }
}
impl From<multiply::TwelveSplit> for Launch {
    fn from(door: multiply::TwelveSplit) -> Self {
        Launch::MultiplyTwelveSplit(door)
    }
}
impl From<multiply::TwelveSilu> for Launch {
    fn from(door: multiply::TwelveSilu) -> Self {
        Launch::MultiplyTwelveSilu(door)
    }
}
impl From<multiply::TwelveDeal> for Launch {
    fn from(door: multiply::TwelveDeal) -> Self {
        Launch::MultiplyTwelveDeal(door)
    }
}
impl From<multiply::TwelveRows> for Launch {
    fn from(door: multiply::TwelveRows) -> Self {
        Launch::MultiplyTwelveRows(door)
    }
}
impl From<norm::First> for Launch {
    fn from(door: norm::First) -> Self {
        Launch::NormFirst(door)
    }
}
impl From<norm::Sandwich> for Launch {
    fn from(door: norm::Sandwich) -> Self {
        Launch::NormSandwich(door)
    }
}
impl From<norm::Rms> for Launch {
    fn from(door: norm::Rms) -> Self {
        Launch::NormRms(door)
    }
}
impl From<norm::FirstHalf> for Launch {
    fn from(door: norm::FirstHalf) -> Self {
        Launch::NormFirstHalf(door)
    }
}
impl From<round::Walk> for Launch {
    fn from(door: round::Walk) -> Self {
        Launch::RoundWalk(door)
    }
}
impl From<round::Qwen> for Launch {
    fn from(door: round::Qwen) -> Self {
        Launch::RoundQwen(door)
    }
}
impl From<round::QwenCards> for Launch {
    fn from(door: round::QwenCards) -> Self {
        Launch::RoundQwenCards(door)
    }
}
impl From<round::Nano> for Launch {
    fn from(door: round::Nano) -> Self {
        Launch::RoundNano(door)
    }
}
impl From<round::NanoDraft> for Launch {
    fn from(door: round::NanoDraft) -> Self {
        Launch::RoundNanoDraft(door)
    }
}
impl From<round::QwenLayers> for Launch {
    fn from(door: round::QwenLayers) -> Self {
        Launch::RoundQwenLayers(door)
    }
}
impl From<round::QwenLayersOne> for Launch {
    fn from(door: round::QwenLayersOne) -> Self {
        Launch::RoundQwenLayersOne(door)
    }
}
impl From<round::QwenLayersTwelveOne> for Launch {
    fn from(door: round::QwenLayersTwelveOne) -> Self {
        Launch::RoundQwenLayersTwelveOne(door)
    }
}
impl From<state::Expand> for Launch {
    fn from(door: state::Expand) -> Self {
        Launch::StateExpand(door)
    }
}
impl From<state::Mix> for Launch {
    fn from(door: state::Mix) -> Self {
        Launch::StateMix(door)
    }
}
impl From<state::Inject> for Launch {
    fn from(door: state::Inject) -> Self {
        Launch::StateInject(door)
    }
}
impl From<state::Lexical> for Launch {
    fn from(door: state::Lexical) -> Self {
        Launch::StateLexical(door)
    }
}
impl From<state::Delta> for Launch {
    fn from(door: state::Delta) -> Self {
        Launch::StateDelta(door)
    }
}
impl From<state::AddMix> for Launch {
    fn from(door: state::AddMix) -> Self {
        Launch::StateAddMix(door)
    }
}
impl From<state::Triple> for Launch {
    fn from(door: state::Triple) -> Self {
        Launch::StateTriple(door)
    }
}
impl From<state::ReadThree> for Launch {
    fn from(door: state::ReadThree) -> Self {
        Launch::StateReadThree(door)
    }
}
impl From<state::WriteThree> for Launch {
    fn from(door: state::WriteThree) -> Self {
        Launch::StateWriteThree(door)
    }
}
impl From<state::NanoReadLatent> for Launch {
    fn from(door: state::NanoReadLatent) -> Self {
        Launch::StateNanoReadLatent(door)
    }
}
impl From<state::NanoReadOwn> for Launch {
    fn from(door: state::NanoReadOwn) -> Self {
        Launch::StateNanoReadOwn(door)
    }
}
impl From<state::NanoBetween> for Launch {
    fn from(door: state::NanoBetween) -> Self {
        Launch::StateNanoBetween(door)
    }
}
impl From<state::NanoWords> for Launch {
    fn from(door: state::NanoWords) -> Self {
        Launch::StateNanoWords(door)
    }
}
impl From<state::NanoFinal> for Launch {
    fn from(door: state::NanoFinal) -> Self {
        Launch::StateNanoFinal(door)
    }
}
impl From<state::NanoReadShare> for Launch {
    fn from(door: state::NanoReadShare) -> Self {
        Launch::StateNanoReadShare(door)
    }
}
impl From<state::NanoReadUp> for Launch {
    fn from(door: state::NanoReadUp) -> Self {
        Launch::StateNanoReadUp(door)
    }
}
impl From<state::NanoReadRows> for Launch {
    fn from(door: state::NanoReadRows) -> Self {
        Launch::StateNanoReadRows(door)
    }
}
impl From<state::NanoReadWide> for Launch {
    fn from(door: state::NanoReadWide) -> Self {
        Launch::StateNanoReadWide(door)
    }
}
impl From<state::NanoRead> for Launch {
    fn from(door: state::NanoRead) -> Self {
        Launch::StateNanoRead(door)
    }
}
impl From<state::Gdp> for Launch {
    fn from(door: state::Gdp) -> Self {
        Launch::StateGdp(door)
    }
}
impl From<state::Seed> for Launch {
    fn from(door: state::Seed) -> Self {
        Launch::StateSeed(door)
    }
}
impl From<state::SeedStamp> for Launch {
    fn from(door: state::SeedStamp) -> Self {
        Launch::StateSeedStamp(door)
    }
}
impl From<state::SeedStampMany> for Launch {
    fn from(door: state::SeedStampMany) -> Self {
        Launch::StateSeedStampMany(door)
    }
}
impl From<state::Engram> for Launch {
    fn from(door: state::Engram) -> Self {
        Launch::StateEngram(door)
    }
}
impl From<state::EngramRows> for Launch {
    fn from(door: state::EngramRows) -> Self {
        Launch::StateEngramRows(door)
    }
}
impl From<state::EngramGate> for Launch {
    fn from(door: state::EngramGate) -> Self {
        Launch::StateEngramGate(door)
    }
}
impl From<state::EngramRows8> for Launch {
    fn from(door: state::EngramRows8) -> Self {
        Launch::StateEngramRows8(door)
    }
}
impl From<state::EngramGate8> for Launch {
    fn from(door: state::EngramGate8) -> Self {
        Launch::StateEngramGate8(door)
    }
}
impl From<state::Sinkhorn> for Launch {
    fn from(door: state::Sinkhorn) -> Self {
        Launch::StateSinkhorn(door)
    }
}
impl From<state::Transport> for Launch {
    fn from(door: state::Transport) -> Self {
        Launch::StateTransport(door)
    }
}
impl From<state::Tap> for Launch {
    fn from(door: state::Tap) -> Self {
        Launch::StateTap(door)
    }
}
impl From<state::DeltaProject> for Launch {
    fn from(door: state::DeltaProject) -> Self {
        Launch::StateDeltaProject(door)
    }
}
impl From<state::DeltaPart> for Launch {
    fn from(door: state::DeltaPart) -> Self {
        Launch::StateDeltaPart(door)
    }
}
impl From<state::QwenMix> for Launch {
    fn from(door: state::QwenMix) -> Self {
        Launch::StateQwenMix(door)
    }
}
impl From<state::QwenMixer> for Launch {
    fn from(door: state::QwenMixer) -> Self {
        Launch::StateQwenMixer(door)
    }
}
impl From<state::QwenDelta> for Launch {
    fn from(door: state::QwenDelta) -> Self {
        Launch::StateQwenDelta(door)
    }
}
impl From<state::QwenFeatures> for Launch {
    fn from(door: state::QwenFeatures) -> Self {
        Launch::StateQwenFeatures(door)
    }
}
impl From<state::QwenLexed> for Launch {
    fn from(door: state::QwenLexed) -> Self {
        Launch::StateQwenLexed(door)
    }
}
impl From<state::QwenSettle> for Launch {
    fn from(door: state::QwenSettle) -> Self {
        Launch::StateQwenSettle(door)
    }
}
impl From<state::QwenMixerOne> for Launch {
    fn from(door: state::QwenMixerOne) -> Self {
        Launch::StateQwenMixerOne(door)
    }
}
impl From<state::QwenMixerTwelveOne> for Launch {
    fn from(door: state::QwenMixerTwelveOne) -> Self {
        Launch::StateQwenMixerTwelveOne(door)
    }
}
impl From<state::QwenDeltaOne> for Launch {
    fn from(door: state::QwenDeltaOne) -> Self {
        Launch::StateQwenDeltaOne(door)
    }
}
impl From<state::QwenDeltaTwelveOne> for Launch {
    fn from(door: state::QwenDeltaTwelveOne) -> Self {
        Launch::StateQwenDeltaTwelveOne(door)
    }
}
impl From<state::QwenDeltaWideTwelveOne> for Launch {
    fn from(door: state::QwenDeltaWideTwelveOne) -> Self {
        Launch::StateQwenDeltaWideTwelveOne(door)
    }
}
impl From<state::QwenOpenTwelve> for Launch {
    fn from(door: state::QwenOpenTwelve) -> Self {
        Launch::StateQwenOpenTwelve(door)
    }
}
impl From<state::QwenSettleOne> for Launch {
    fn from(door: state::QwenSettleOne) -> Self {
        Launch::StateQwenSettleOne(door)
    }
}
impl From<state::QwenFeaturesOne> for Launch {
    fn from(door: state::QwenFeaturesOne) -> Self {
        Launch::StateQwenFeaturesOne(door)
    }
}
impl From<state::QwenLexedOne> for Launch {
    fn from(door: state::QwenLexedOne) -> Self {
        Launch::StateQwenLexedOne(door)
    }
}
impl From<state::QwenLexical> for Launch {
    fn from(door: state::QwenLexical) -> Self {
        Launch::StateQwenLexical(door)
    }
}
impl From<state::FlashReadRows> for Launch {
    fn from(door: state::FlashReadRows) -> Self {
        Launch::StateFlashReadRows(door)
    }
}
impl From<state::FlashReadGate> for Launch {
    fn from(door: state::FlashReadGate) -> Self {
        Launch::StateFlashReadGate(door)
    }
}
impl From<state::FlashReadFold> for Launch {
    fn from(door: state::FlashReadFold) -> Self {
        Launch::StateFlashReadFold(door)
    }
}
impl From<state::FlashReadUpdate> for Launch {
    fn from(door: state::FlashReadUpdate) -> Self {
        Launch::StateFlashReadUpdate(door)
    }
}
impl From<state::FlashReadMix> for Launch {
    fn from(door: state::FlashReadMix) -> Self {
        Launch::StateFlashReadMix(door)
    }
}
impl From<state::FlashReadPost> for Launch {
    fn from(door: state::FlashReadPost) -> Self {
        Launch::StateFlashReadPost(door)
    }
}
impl From<state::FlashReadWrite> for Launch {
    fn from(door: state::FlashReadWrite) -> Self {
        Launch::StateFlashReadWrite(door)
    }
}
impl From<state::FlashReadTap> for Launch {
    fn from(door: state::FlashReadTap) -> Self {
        Launch::StateFlashReadTap(door)
    }
}
impl From<state::QwenLongDelta> for Launch {
    fn from(door: state::QwenLongDelta) -> Self {
        Launch::StateQwenLongDelta(door)
    }
}
impl From<state::QwenLongLexical> for Launch {
    fn from(door: state::QwenLongLexical) -> Self {
        Launch::StateQwenLongLexical(door)
    }
}
impl From<state::M8> for Launch {
    fn from(door: state::M8) -> Self {
        Launch::StateM8(door)
    }
}
impl From<state::AddM8> for Launch {
    fn from(door: state::AddM8) -> Self {
        Launch::StateAddM8(door)
    }
}
impl From<state::QwenM8> for Launch {
    fn from(door: state::QwenM8) -> Self {
        Launch::StateQwenM8(door)
    }
}
impl From<state::QwenTurnDelta> for Launch {
    fn from(door: state::QwenTurnDelta) -> Self {
        Launch::StateQwenTurnDelta(door)
    }
}
impl From<state::QwenTurnLexical> for Launch {
    fn from(door: state::QwenTurnLexical) -> Self {
        Launch::StateQwenTurnLexical(door)
    }
}
impl From<state::QwenBlockDelta> for Launch {
    fn from(door: state::QwenBlockDelta) -> Self {
        Launch::StateQwenBlockDelta(door)
    }
}
impl From<state::QwenBlockDeltaOne> for Launch {
    fn from(door: state::QwenBlockDeltaOne) -> Self {
        Launch::StateQwenBlockDeltaOne(door)
    }
}
impl From<state::QwenBlockInner> for Launch {
    fn from(door: state::QwenBlockInner) -> Self {
        Launch::StateQwenBlockInner(door)
    }
}
impl From<state::QwenGather> for Launch {
    fn from(door: state::QwenGather) -> Self {
        Launch::StateQwenGather(door)
    }
}
impl From<state::QwenNgram> for Launch {
    fn from(door: state::QwenNgram) -> Self {
        Launch::StateQwenNgram(door)
    }
}
impl From<state::QwenConvolve> for Launch {
    fn from(door: state::QwenConvolve) -> Self {
        Launch::StateQwenConvolve(door)
    }
}
impl From<vision::Patch> for Launch {
    fn from(door: vision::Patch) -> Self {
        Launch::VisionPatch(door)
    }
}
impl From<vision::Dense> for Launch {
    fn from(door: vision::Dense) -> Self {
        Launch::VisionDense(door)
    }
}
impl From<vision::Start> for Launch {
    fn from(door: vision::Start) -> Self {
        Launch::VisionStart(door)
    }
}
impl From<vision::Center> for Launch {
    fn from(door: vision::Center) -> Self {
        Launch::VisionCenter(door)
    }
}
impl From<vision::Turn> for Launch {
    fn from(door: vision::Turn) -> Self {
        Launch::VisionTurn(door)
    }
}
impl From<vision::Attend> for Launch {
    fn from(door: vision::Attend) -> Self {
        Launch::VisionAttend(door)
    }
}
impl From<vision::Add> for Launch {
    fn from(door: vision::Add) -> Self {
        Launch::VisionAdd(door)
    }
}
impl From<vision::Gelu> for Launch {
    fn from(door: vision::Gelu) -> Self {
        Launch::VisionGelu(door)
    }
}
impl From<vision::Shuffle> for Launch {
    fn from(door: vision::Shuffle) -> Self {
        Launch::VisionShuffle(door)
    }
}
impl From<vision::Put> for Launch {
    fn from(door: vision::Put) -> Self {
        Launch::VisionPut(door)
    }
}
impl From<vision::FlashPatch> for Launch {
    fn from(door: vision::FlashPatch) -> Self {
        Launch::VisionFlashPatch(door)
    }
}
impl From<vision::FlashCenter> for Launch {
    fn from(door: vision::FlashCenter) -> Self {
        Launch::VisionFlashCenter(door)
    }
}
impl From<vision::FlashSplit> for Launch {
    fn from(door: vision::FlashSplit) -> Self {
        Launch::VisionFlashSplit(door)
    }
}
impl From<vision::FlashAttend> for Launch {
    fn from(door: vision::FlashAttend) -> Self {
        Launch::VisionFlashAttend(door)
    }
}
impl From<vision::FlashAdd> for Launch {
    fn from(door: vision::FlashAdd) -> Self {
        Launch::VisionFlashAdd(door)
    }
}
impl From<vision::FlashGate> for Launch {
    fn from(door: vision::FlashGate) -> Self {
        Launch::VisionFlashGate(door)
    }
}
impl From<vision::FlashCells> for Launch {
    fn from(door: vision::FlashCells) -> Self {
        Launch::VisionFlashCells(door)
    }
}
impl From<vision::FlashWiden> for Launch {
    fn from(door: vision::FlashWiden) -> Self {
        Launch::VisionFlashWiden(door)
    }
}
impl From<vision::FlashRows> for Launch {
    fn from(door: vision::FlashRows) -> Self {
        Launch::VisionFlashRows(door)
    }
}
impl From<vision::FlashFrame> for Launch {
    fn from(door: vision::FlashFrame) -> Self {
        Launch::VisionFlashFrame(door)
    }
}
impl From<vision::FlashOver> for Launch {
    fn from(door: vision::FlashOver) -> Self {
        Launch::VisionFlashOver(door)
    }
}
impl From<vision::QwenPatch> for Launch {
    fn from(door: vision::QwenPatch) -> Self {
        Launch::VisionQwenPatch(door)
    }
}
impl From<vision::QwenCenter> for Launch {
    fn from(door: vision::QwenCenter) -> Self {
        Launch::VisionQwenCenter(door)
    }
}
impl From<vision::QwenDense> for Launch {
    fn from(door: vision::QwenDense) -> Self {
        Launch::VisionQwenDense(door)
    }
}
impl From<vision::QwenTurn> for Launch {
    fn from(door: vision::QwenTurn) -> Self {
        Launch::VisionQwenTurn(door)
    }
}
impl From<vision::QwenAttend> for Launch {
    fn from(door: vision::QwenAttend) -> Self {
        Launch::VisionQwenAttend(door)
    }
}
impl From<vision::QwenAdd> for Launch {
    fn from(door: vision::QwenAdd) -> Self {
        Launch::VisionQwenAdd(door)
    }
}
impl From<vision::QwenOver> for Launch {
    fn from(door: vision::QwenOver) -> Self {
        Launch::VisionQwenOver(door)
    }
}

impl Kernels {
    /// Opens the libraries in this folder; one that was built for other doors is refused.
    pub fn open(folder: &Path) -> Done<Self> {
        Ok(Self {
            attention: attention::Attention::open(folder)?,
            draft: draft::Draft::open(folder)?,
            draw: draw::Draw::open(folder)?,
            experts: experts::Experts::open(folder)?,
            head: head::Head::open(folder)?,
            links: links::Links::open(folder)?,
            multiply: multiply::Multiply::open(folder)?,
            norm: norm::Norm::open(folder)?,
            round: round::Round::open(folder)?,
            state: state::State::open(folder)?,
            vision: vision::Vision::open(folder)?,
        })
    }

    /// Makes ready on this card what must be ready before anything waits. Once a card, at the start.
    pub fn prepare<'id>(&self, on: &impl Orders<'id>) -> Done {
        self.attention.prepare(on.handle())?;
        self.draft.prepare(on.handle())?;
        self.draw.prepare(on.handle())?;
        self.experts.prepare(on.handle())?;
        self.head.prepare(on.handle())?;
        self.links.prepare(on.handle())?;
        self.multiply.prepare(on.handle())?;
        self.norm.prepare(on.handle())?;
        self.round.prepare(on.handle())?;
        self.state.prepare(on.handle())?;
        self.vision.prepare(on.handle())?;
        Ok(())
    }

    /// Puts one program in line.
    pub fn launch<'id>(&self, on: &impl Orders<'id>, ground: &Ground<'id>, launch: &Launch) -> Done {
        match launch {
            Launch::AttentionRoundWindow(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionRoundAll(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionRoundsWindow(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionRoundsAll(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionKeepWindow(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionKeepAll(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionPromptWindow(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionPromptAll(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionIndexed(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionIndexKeys(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionNanoRead(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionNanoReadRaw(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionNanoReadTp(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionNanoReadRank(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionNanoReadLong(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionNanoPass(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionNanoPassAsks(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionSparseMqa(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentAsk(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentRoundAsk(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentPromptAsk(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentSplit(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentQuery(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentQueries(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentGroups(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentBack(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentEngram(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionEightSplit(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionEightSolo(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionEightQuery(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionEightGroups(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionEightBack(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionEightEngram(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentPair(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentSingle(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentPromptPair(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentPromptSingle(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentStore(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentNear(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentRead(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentSeek(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentOwn(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentSend(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentContend(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentBest(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentBestRemap(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentWide(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentNorm128(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentNorm512(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentNorm1280(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentWindow(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentFew(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentScores(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentValues(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentPublish(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentClear(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentHigh(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentLow(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentCounts(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentPick(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentPack(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentPlace(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentPush(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentTake(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentLong(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentCut(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentBlocks(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentRefine(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentFp8(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentWindow32(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentValues32(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatent(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionCompress(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionSelect(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionAttend(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentFrame(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentScan(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentSum(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentPost(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentRemap(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentMixed(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionEightMixed(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionEightNear(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentAttend(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentRaw(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentClock(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionEightClock(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentFinish(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentSolo(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentReset(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentAppend(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentSeekMixed(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentIndexClock(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionEightIndexAsk(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentShare(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentShort(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionEightSeekMixed(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionEightOwn(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionEightShare(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionEightSend(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionEightContend(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionEightBest(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionEightWide(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionEightShort(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentClockBoth(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentCompressPair(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentCompressSingle(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionEightCompressPair(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionEightCompressSingle(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentPrompt8(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentPrompt5(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionIndexedProject(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionIndexedPart(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionQwenHeads(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionQwenHeadsOne(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionQwenHeadsTwelveOne(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionQwenHeadsWideOne(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionQwenHeadsWideTwelveOne(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentPromptSplit(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentPromptRead(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentPromptHot(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentPromptKeys(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentPromptPlace(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentPromptSpread(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentPromptScatter(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentPromptMeet(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentPromptProduct(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentPromptOutput(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentPromptDown(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentPromptExpand(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentPromptPush(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentPromptTake(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentPromptQueries(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentPromptWeights(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionLatentPromptClock(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionQwenLongIndex(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionQwenLongInner(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionQwenLongIndexOne(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionInkTable(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionInkLocal(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionInkGlobal(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionRoundEight(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionRoundsEight(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionKeepEight(door) => door.go(&self.attention, ground, on.handle()),
            Launch::AttentionPromptEight(door) => door.go(&self.attention, ground, on.handle()),
            Launch::DraftTap(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftFollow(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftShift(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftFeatures(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftRemember(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftBegin(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftShiftEight(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftProject(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftFilter(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftJoin(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftProduct(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftTurn(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftLook(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftCollect(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftMasks(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftLists(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftRank(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftEdges(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftPropose(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftSizedTap(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftSizedTapTen(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftHalfFeatures(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftHalfFeaturesTen(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftSizedFilter(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftSizedTurn(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftSizedLists(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftSizedRank(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftSizedEdges(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftPair(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftPrior(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftBranch(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftResidual(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftSparkVerify(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftSparkVerifyFour(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftSparkAttend(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftSparkAttendMany(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftSparkContext(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftSparkContextMany(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftSparkHead(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftSparkChain(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftSparkChainFour(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftSparkChainFourMany(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftSparkDraw(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftSparkWeigh(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftSparkLast(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftSparkDrawFour(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftSparkWeighFour(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftSparkLastFour(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftSparkOpen(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftSparkOpenMany(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftSparkUp(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftSparkUpMany(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftSparkDown(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftSparkDownMany(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftSparkSettle(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftSparkSettleMany(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftVerify(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftContext(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftMarkov(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftQwenHead(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftQwenHistory(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftDenseSeed(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftDenseJoin(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftDenseKeep(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftDenseKeepFour(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftCausal(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftQwenPast(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftQwenPastOne(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftQwenPastTen(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftQwenPastTenOne(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftQwenBlock(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftQwenBlockOne(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftQwenBlockFour(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftQwenBlockFourOne(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftQwenRings(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftChain(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftSparkStamp(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftSparkConfirm(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftSparkConfirmWide(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftSparkFlat(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftSparkNote(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftSparkLogits(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftSparkPanel(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftSparkScan(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftSparkSift(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftSparkFlatHead(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftSparkFlatHeadMulti(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftSparkScanMany(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftSparkChainHeadMulti(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftSparkSiftConfirm(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftSparkSiftConfirmMany(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftNanoKeys(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftNanoSearch(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftQwenScreen(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftQwenJoin(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftQwenPick(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftQwenPickOne(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DraftBeginHalf(door) => door.go(&self.draft, ground, on.handle()),
            Launch::DrawTiles(door) => door.go(&self.draw, ground, on.handle()),
            Launch::DrawChoose(door) => door.go(&self.draw, ground, on.handle()),
            Launch::DrawPick(door) => door.go(&self.draw, ground, on.handle()),
            Launch::DrawAdjust(door) => door.go(&self.draw, ground, on.handle()),
            Launch::DrawMask(door) => door.go(&self.draw, ground, on.handle()),
            Launch::DrawLogprobs(door) => door.go(&self.draw, ground, on.handle()),
            Launch::ExpertsRoute(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsSkinny(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsShared(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsDirect(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsSquared(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsNanoReadJoin(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsNanoReadTail(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsNanoReadDown(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsNanoReadLinear(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsNanoReadRouter(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsChooseTen(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsLatent(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsNanoReadBeside(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsNanoPassMix(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsNanoRead(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsRankSlots(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsBank(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsSixMoe(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsSixBalance(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsEightMoe(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsEightBalance(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsFlashRead(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsFlashThird(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsFlashAct(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsFlashJoin(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsFlashJoinPost(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsQwenRoute(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsQwenSend(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsQwenMoe(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsQwenMoeOne(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsQwenMoeTwelveOne(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsQwenWideOne(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsQwenWideTwelveOne(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsQwenPostOne(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsFlashLogits(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsFlashChoose(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsQwenLongRoute(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsQwenRows(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsQwenRowsOne(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsQwenSharedOne(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsQwenShortGate(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsPlacedSix(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsPlacedRead(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsKeep(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsKeepSix(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsForget(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsTimeRead(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsSplitRead(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsPrefetchRead(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsSplitSweep(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsSweepSend(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsSweepSum(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsBankChoose(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsRefill(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsBankBring(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsBankRest(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsBankGate(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsBankDown(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsBankKeep(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsSweepPost(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsHostSix(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsHostPost(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsHostSum(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsExl3Read(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsMixedRead(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsCrewSix(door) => door.go(&self.experts, ground, on.handle()),
            Launch::ExpertsCrewEight(door) => door.go(&self.experts, ground, on.handle()),
            Launch::HeadCapped(door) => door.go(&self.head, ground, on.handle()),
            Launch::HeadGreedyHalf(door) => door.go(&self.head, ground, on.handle()),
            Launch::HeadShortlist(door) => door.go(&self.head, ground, on.handle()),
            Launch::HeadGuess(door) => door.go(&self.head, ground, on.handle()),
            Launch::HeadWinner(door) => door.go(&self.head, ground, on.handle()),
            Launch::HeadScan(door) => door.go(&self.head, ground, on.handle()),
            Launch::HeadNanoSift(door) => door.go(&self.head, ground, on.handle()),
            Launch::HeadQwenSift(door) => door.go(&self.head, ground, on.handle()),
            Launch::HeadQwenSiftOne(door) => door.go(&self.head, ground, on.handle()),
            Launch::HeadQwenSiftWideOne(door) => door.go(&self.head, ground, on.handle()),
            Launch::LinksAttend(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksSum(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksSumRows(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksSumPosted(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksSandwich(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksFinish(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksKeep(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksInlet(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksOutlet(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksBest(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksTiles(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksScores(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksTable(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksShift(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksRemember(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksLook(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksRank(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksPropose(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksStage(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksReceipt(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksStageEight(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksReceiptMulti(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksDeal(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksOwn(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksSpread(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksTap(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksFeatures(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksQwenSum(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksQwenBest(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksQwenScores(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksNanoWide(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksNanoLatent(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksCarry(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksSixSettle(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksHostSettle(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksSixGather(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksSixSettleTap(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksHostSettleTap(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksEightSettle(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksEightSettleTap(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksEightGather(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksQwenOut(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksShuttle(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksQwenLongOut(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksQwenLongSend(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksQwenLongGather(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksQwenLongReduce(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksQwenShareHeads(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksQwenOwnHeads(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksQwenShareExperts(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksQwenLongMix(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksQwenFirstMix(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksQwenDelta(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksQwenIndexed(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksQwenPackedOut(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksQwenPick(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksQwenLexicalGather(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksQwenRank(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksQwenProject(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksInkMix(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksInkExit16(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksInkExit32(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksInkExit47(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksTwelve(door) => door.go(&self.links, ground, on.handle()),
            Launch::LinksAttendEight(door) => door.go(&self.links, ground, on.handle()),
            Launch::MultiplyPlain(door) => door.go(&self.multiply, ground, on.handle()),
            Launch::MultiplySplit(door) => door.go(&self.multiply, ground, on.handle()),
            Launch::MultiplySilu(door) => door.go(&self.multiply, ground, on.handle()),
            Launch::MultiplyTallPlain(door) => door.go(&self.multiply, ground, on.handle()),
            Launch::MultiplyTallSplit(door) => door.go(&self.multiply, ground, on.handle()),
            Launch::MultiplyTallSilu(door) => door.go(&self.multiply, ground, on.handle()),
            Launch::MultiplyLtPlain(door) => door.go(&self.multiply, ground, on.handle()),
            Launch::MultiplyLtSplit(door) => door.go(&self.multiply, ground, on.handle()),
            Launch::MultiplyLtSilu(door) => door.go(&self.multiply, ground, on.handle()),
            Launch::MultiplyTallTaps(door) => door.go(&self.multiply, ground, on.handle()),
            Launch::MultiplyNanoPanel(door) => door.go(&self.multiply, ground, on.handle()),
            Launch::MultiplyHalfRows(door) => door.go(&self.multiply, ground, on.handle()),
            Launch::MultiplyQpn8(door) => door.go(&self.multiply, ground, on.handle()),
            Launch::MultiplyInkOpenLocal(door) => door.go(&self.multiply, ground, on.handle()),
            Launch::MultiplyInkOpenGlobal(door) => door.go(&self.multiply, ground, on.handle()),
            Launch::MultiplyInkOpenOut(door) => door.go(&self.multiply, ground, on.handle()),
            Launch::MultiplyInkWide(door) => door.go(&self.multiply, ground, on.handle()),
            Launch::MultiplyTwelvePlain(door) => door.go(&self.multiply, ground, on.handle()),
            Launch::MultiplyTwelveSplit(door) => door.go(&self.multiply, ground, on.handle()),
            Launch::MultiplyTwelveSilu(door) => door.go(&self.multiply, ground, on.handle()),
            Launch::MultiplyTwelveDeal(door) => door.go(&self.multiply, ground, on.handle()),
            Launch::MultiplyTwelveRows(door) => door.go(&self.multiply, ground, on.handle()),
            Launch::NormFirst(door) => door.go(&self.norm, ground, on.handle()),
            Launch::NormSandwich(door) => door.go(&self.norm, ground, on.handle()),
            Launch::NormRms(door) => door.go(&self.norm, ground, on.handle()),
            Launch::NormFirstHalf(door) => door.go(&self.norm, ground, on.handle()),
            Launch::RoundWalk(door) => door.go(&self.round, ground, on.handle()),
            Launch::RoundQwen(door) => door.go(&self.round, ground, on.handle()),
            Launch::RoundQwenCards(door) => door.go(&self.round, ground, on.handle()),
            Launch::RoundNano(door) => door.go(&self.round, ground, on.handle()),
            Launch::RoundNanoDraft(door) => door.go(&self.round, ground, on.handle()),
            Launch::RoundQwenLayers(door) => door.go(&self.round, ground, on.handle()),
            Launch::RoundQwenLayersOne(door) => door.go(&self.round, ground, on.handle()),
            Launch::RoundQwenLayersTwelveOne(door) => door.go(&self.round, ground, on.handle()),
            Launch::StateExpand(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateMix(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateInject(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateLexical(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateDelta(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateAddMix(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateTriple(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateReadThree(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateWriteThree(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateNanoReadLatent(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateNanoReadOwn(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateNanoBetween(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateNanoWords(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateNanoFinal(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateNanoReadShare(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateNanoReadUp(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateNanoReadRows(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateNanoReadWide(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateNanoRead(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateGdp(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateSeed(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateSeedStamp(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateSeedStampMany(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateEngram(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateEngramRows(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateEngramGate(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateEngramRows8(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateEngramGate8(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateSinkhorn(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateTransport(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateTap(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateDeltaProject(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateDeltaPart(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateQwenMix(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateQwenMixer(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateQwenDelta(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateQwenFeatures(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateQwenLexed(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateQwenSettle(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateQwenMixerOne(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateQwenMixerTwelveOne(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateQwenDeltaOne(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateQwenDeltaTwelveOne(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateQwenDeltaWideTwelveOne(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateQwenOpenTwelve(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateQwenSettleOne(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateQwenFeaturesOne(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateQwenLexedOne(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateQwenLexical(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateFlashReadRows(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateFlashReadGate(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateFlashReadFold(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateFlashReadUpdate(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateFlashReadMix(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateFlashReadPost(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateFlashReadWrite(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateFlashReadTap(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateQwenLongDelta(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateQwenLongLexical(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateM8(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateAddM8(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateQwenM8(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateQwenTurnDelta(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateQwenTurnLexical(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateQwenBlockDelta(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateQwenBlockDeltaOne(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateQwenBlockInner(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateQwenGather(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateQwenNgram(door) => door.go(&self.state, ground, on.handle()),
            Launch::StateQwenConvolve(door) => door.go(&self.state, ground, on.handle()),
            Launch::VisionPatch(door) => door.go(&self.vision, ground, on.handle()),
            Launch::VisionDense(door) => door.go(&self.vision, ground, on.handle()),
            Launch::VisionStart(door) => door.go(&self.vision, ground, on.handle()),
            Launch::VisionCenter(door) => door.go(&self.vision, ground, on.handle()),
            Launch::VisionTurn(door) => door.go(&self.vision, ground, on.handle()),
            Launch::VisionAttend(door) => door.go(&self.vision, ground, on.handle()),
            Launch::VisionAdd(door) => door.go(&self.vision, ground, on.handle()),
            Launch::VisionGelu(door) => door.go(&self.vision, ground, on.handle()),
            Launch::VisionShuffle(door) => door.go(&self.vision, ground, on.handle()),
            Launch::VisionPut(door) => door.go(&self.vision, ground, on.handle()),
            Launch::VisionFlashPatch(door) => door.go(&self.vision, ground, on.handle()),
            Launch::VisionFlashCenter(door) => door.go(&self.vision, ground, on.handle()),
            Launch::VisionFlashSplit(door) => door.go(&self.vision, ground, on.handle()),
            Launch::VisionFlashAttend(door) => door.go(&self.vision, ground, on.handle()),
            Launch::VisionFlashAdd(door) => door.go(&self.vision, ground, on.handle()),
            Launch::VisionFlashGate(door) => door.go(&self.vision, ground, on.handle()),
            Launch::VisionFlashCells(door) => door.go(&self.vision, ground, on.handle()),
            Launch::VisionFlashWiden(door) => door.go(&self.vision, ground, on.handle()),
            Launch::VisionFlashRows(door) => door.go(&self.vision, ground, on.handle()),
            Launch::VisionFlashFrame(door) => door.go(&self.vision, ground, on.handle()),
            Launch::VisionFlashOver(door) => door.go(&self.vision, ground, on.handle()),
            Launch::VisionQwenPatch(door) => door.go(&self.vision, ground, on.handle()),
            Launch::VisionQwenCenter(door) => door.go(&self.vision, ground, on.handle()),
            Launch::VisionQwenDense(door) => door.go(&self.vision, ground, on.handle()),
            Launch::VisionQwenTurn(door) => door.go(&self.vision, ground, on.handle()),
            Launch::VisionQwenAttend(door) => door.go(&self.vision, ground, on.handle()),
            Launch::VisionQwenAdd(door) => door.go(&self.vision, ground, on.handle()),
            Launch::VisionQwenOver(door) => door.go(&self.vision, ground, on.handle()),
        }
    }
}

impl Launch {
    pub fn name(&self) -> &'static str {
        match self {
            Launch::AttentionRoundWindow(_) => attention::RoundWindow::NAME,
            Launch::AttentionRoundAll(_) => attention::RoundAll::NAME,
            Launch::AttentionRoundsWindow(_) => attention::RoundsWindow::NAME,
            Launch::AttentionRoundsAll(_) => attention::RoundsAll::NAME,
            Launch::AttentionKeepWindow(_) => attention::KeepWindow::NAME,
            Launch::AttentionKeepAll(_) => attention::KeepAll::NAME,
            Launch::AttentionPromptWindow(_) => attention::PromptWindow::NAME,
            Launch::AttentionPromptAll(_) => attention::PromptAll::NAME,
            Launch::AttentionIndexed(_) => attention::Indexed::NAME,
            Launch::AttentionIndexKeys(_) => attention::IndexKeys::NAME,
            Launch::AttentionNanoRead(_) => attention::NanoRead::NAME,
            Launch::AttentionNanoReadRaw(_) => attention::NanoReadRaw::NAME,
            Launch::AttentionNanoReadTp(_) => attention::NanoReadTp::NAME,
            Launch::AttentionNanoReadRank(_) => attention::NanoReadRank::NAME,
            Launch::AttentionNanoReadLong(_) => attention::NanoReadLong::NAME,
            Launch::AttentionNanoPass(_) => attention::NanoPass::NAME,
            Launch::AttentionNanoPassAsks(_) => attention::NanoPassAsks::NAME,
            Launch::AttentionSparseMqa(_) => attention::SparseMqa::NAME,
            Launch::AttentionLatentAsk(_) => attention::LatentAsk::NAME,
            Launch::AttentionLatentRoundAsk(_) => attention::LatentRoundAsk::NAME,
            Launch::AttentionLatentPromptAsk(_) => attention::LatentPromptAsk::NAME,
            Launch::AttentionLatentSplit(_) => attention::LatentSplit::NAME,
            Launch::AttentionLatentQuery(_) => attention::LatentQuery::NAME,
            Launch::AttentionLatentQueries(_) => attention::LatentQueries::NAME,
            Launch::AttentionLatentGroups(_) => attention::LatentGroups::NAME,
            Launch::AttentionLatentBack(_) => attention::LatentBack::NAME,
            Launch::AttentionLatentEngram(_) => attention::LatentEngram::NAME,
            Launch::AttentionEightSplit(_) => attention::EightSplit::NAME,
            Launch::AttentionEightSolo(_) => attention::EightSolo::NAME,
            Launch::AttentionEightQuery(_) => attention::EightQuery::NAME,
            Launch::AttentionEightGroups(_) => attention::EightGroups::NAME,
            Launch::AttentionEightBack(_) => attention::EightBack::NAME,
            Launch::AttentionEightEngram(_) => attention::EightEngram::NAME,
            Launch::AttentionLatentPair(_) => attention::LatentPair::NAME,
            Launch::AttentionLatentSingle(_) => attention::LatentSingle::NAME,
            Launch::AttentionLatentPromptPair(_) => attention::LatentPromptPair::NAME,
            Launch::AttentionLatentPromptSingle(_) => attention::LatentPromptSingle::NAME,
            Launch::AttentionLatentStore(_) => attention::LatentStore::NAME,
            Launch::AttentionLatentNear(_) => attention::LatentNear::NAME,
            Launch::AttentionLatentRead(_) => attention::LatentRead::NAME,
            Launch::AttentionLatentSeek(_) => attention::LatentSeek::NAME,
            Launch::AttentionLatentOwn(_) => attention::LatentOwn::NAME,
            Launch::AttentionLatentSend(_) => attention::LatentSend::NAME,
            Launch::AttentionLatentContend(_) => attention::LatentContend::NAME,
            Launch::AttentionLatentBest(_) => attention::LatentBest::NAME,
            Launch::AttentionLatentBestRemap(_) => attention::LatentBestRemap::NAME,
            Launch::AttentionLatentWide(_) => attention::LatentWide::NAME,
            Launch::AttentionLatentNorm128(_) => attention::LatentNorm128::NAME,
            Launch::AttentionLatentNorm512(_) => attention::LatentNorm512::NAME,
            Launch::AttentionLatentNorm1280(_) => attention::LatentNorm1280::NAME,
            Launch::AttentionLatentWindow(_) => attention::LatentWindow::NAME,
            Launch::AttentionLatentFew(_) => attention::LatentFew::NAME,
            Launch::AttentionLatentScores(_) => attention::LatentScores::NAME,
            Launch::AttentionLatentValues(_) => attention::LatentValues::NAME,
            Launch::AttentionLatentPublish(_) => attention::LatentPublish::NAME,
            Launch::AttentionLatentClear(_) => attention::LatentClear::NAME,
            Launch::AttentionLatentHigh(_) => attention::LatentHigh::NAME,
            Launch::AttentionLatentLow(_) => attention::LatentLow::NAME,
            Launch::AttentionLatentCounts(_) => attention::LatentCounts::NAME,
            Launch::AttentionLatentPick(_) => attention::LatentPick::NAME,
            Launch::AttentionLatentPack(_) => attention::LatentPack::NAME,
            Launch::AttentionLatentPlace(_) => attention::LatentPlace::NAME,
            Launch::AttentionLatentPush(_) => attention::LatentPush::NAME,
            Launch::AttentionLatentTake(_) => attention::LatentTake::NAME,
            Launch::AttentionLatentLong(_) => attention::LatentLong::NAME,
            Launch::AttentionLatentCut(_) => attention::LatentCut::NAME,
            Launch::AttentionLatentBlocks(_) => attention::LatentBlocks::NAME,
            Launch::AttentionLatentRefine(_) => attention::LatentRefine::NAME,
            Launch::AttentionLatentFp8(_) => attention::LatentFp8::NAME,
            Launch::AttentionLatentWindow32(_) => attention::LatentWindow32::NAME,
            Launch::AttentionLatentValues32(_) => attention::LatentValues32::NAME,
            Launch::AttentionLatent(_) => attention::Latent::NAME,
            Launch::AttentionCompress(_) => attention::Compress::NAME,
            Launch::AttentionSelect(_) => attention::Select::NAME,
            Launch::AttentionAttend(_) => attention::Attend::NAME,
            Launch::AttentionLatentFrame(_) => attention::LatentFrame::NAME,
            Launch::AttentionLatentScan(_) => attention::LatentScan::NAME,
            Launch::AttentionLatentSum(_) => attention::LatentSum::NAME,
            Launch::AttentionLatentPost(_) => attention::LatentPost::NAME,
            Launch::AttentionLatentRemap(_) => attention::LatentRemap::NAME,
            Launch::AttentionLatentMixed(_) => attention::LatentMixed::NAME,
            Launch::AttentionEightMixed(_) => attention::EightMixed::NAME,
            Launch::AttentionEightNear(_) => attention::EightNear::NAME,
            Launch::AttentionLatentAttend(_) => attention::LatentAttend::NAME,
            Launch::AttentionLatentRaw(_) => attention::LatentRaw::NAME,
            Launch::AttentionLatentClock(_) => attention::LatentClock::NAME,
            Launch::AttentionEightClock(_) => attention::EightClock::NAME,
            Launch::AttentionLatentFinish(_) => attention::LatentFinish::NAME,
            Launch::AttentionLatentSolo(_) => attention::LatentSolo::NAME,
            Launch::AttentionLatentReset(_) => attention::LatentReset::NAME,
            Launch::AttentionLatentAppend(_) => attention::LatentAppend::NAME,
            Launch::AttentionLatentSeekMixed(_) => attention::LatentSeekMixed::NAME,
            Launch::AttentionLatentIndexClock(_) => attention::LatentIndexClock::NAME,
            Launch::AttentionEightIndexAsk(_) => attention::EightIndexAsk::NAME,
            Launch::AttentionLatentShare(_) => attention::LatentShare::NAME,
            Launch::AttentionLatentShort(_) => attention::LatentShort::NAME,
            Launch::AttentionEightSeekMixed(_) => attention::EightSeekMixed::NAME,
            Launch::AttentionEightOwn(_) => attention::EightOwn::NAME,
            Launch::AttentionEightShare(_) => attention::EightShare::NAME,
            Launch::AttentionEightSend(_) => attention::EightSend::NAME,
            Launch::AttentionEightContend(_) => attention::EightContend::NAME,
            Launch::AttentionEightBest(_) => attention::EightBest::NAME,
            Launch::AttentionEightWide(_) => attention::EightWide::NAME,
            Launch::AttentionEightShort(_) => attention::EightShort::NAME,
            Launch::AttentionLatentClockBoth(_) => attention::LatentClockBoth::NAME,
            Launch::AttentionLatentCompressPair(_) => attention::LatentCompressPair::NAME,
            Launch::AttentionLatentCompressSingle(_) => attention::LatentCompressSingle::NAME,
            Launch::AttentionEightCompressPair(_) => attention::EightCompressPair::NAME,
            Launch::AttentionEightCompressSingle(_) => attention::EightCompressSingle::NAME,
            Launch::AttentionLatentPrompt8(_) => attention::LatentPrompt8::NAME,
            Launch::AttentionLatentPrompt5(_) => attention::LatentPrompt5::NAME,
            Launch::AttentionIndexedProject(_) => attention::IndexedProject::NAME,
            Launch::AttentionIndexedPart(_) => attention::IndexedPart::NAME,
            Launch::AttentionQwenHeads(_) => attention::QwenHeads::NAME,
            Launch::AttentionQwenHeadsOne(_) => attention::QwenHeadsOne::NAME,
            Launch::AttentionQwenHeadsTwelveOne(_) => attention::QwenHeadsTwelveOne::NAME,
            Launch::AttentionQwenHeadsWideOne(_) => attention::QwenHeadsWideOne::NAME,
            Launch::AttentionQwenHeadsWideTwelveOne(_) => attention::QwenHeadsWideTwelveOne::NAME,
            Launch::AttentionLatentPromptSplit(_) => attention::LatentPromptSplit::NAME,
            Launch::AttentionLatentPromptRead(_) => attention::LatentPromptRead::NAME,
            Launch::AttentionLatentPromptHot(_) => attention::LatentPromptHot::NAME,
            Launch::AttentionLatentPromptKeys(_) => attention::LatentPromptKeys::NAME,
            Launch::AttentionLatentPromptPlace(_) => attention::LatentPromptPlace::NAME,
            Launch::AttentionLatentPromptSpread(_) => attention::LatentPromptSpread::NAME,
            Launch::AttentionLatentPromptScatter(_) => attention::LatentPromptScatter::NAME,
            Launch::AttentionLatentPromptMeet(_) => attention::LatentPromptMeet::NAME,
            Launch::AttentionLatentPromptProduct(_) => attention::LatentPromptProduct::NAME,
            Launch::AttentionLatentPromptOutput(_) => attention::LatentPromptOutput::NAME,
            Launch::AttentionLatentPromptDown(_) => attention::LatentPromptDown::NAME,
            Launch::AttentionLatentPromptExpand(_) => attention::LatentPromptExpand::NAME,
            Launch::AttentionLatentPromptPush(_) => attention::LatentPromptPush::NAME,
            Launch::AttentionLatentPromptTake(_) => attention::LatentPromptTake::NAME,
            Launch::AttentionLatentPromptQueries(_) => attention::LatentPromptQueries::NAME,
            Launch::AttentionLatentPromptWeights(_) => attention::LatentPromptWeights::NAME,
            Launch::AttentionLatentPromptClock(_) => attention::LatentPromptClock::NAME,
            Launch::AttentionQwenLongIndex(_) => attention::QwenLongIndex::NAME,
            Launch::AttentionQwenLongInner(_) => attention::QwenLongInner::NAME,
            Launch::AttentionQwenLongIndexOne(_) => attention::QwenLongIndexOne::NAME,
            Launch::AttentionInkTable(_) => attention::InkTable::NAME,
            Launch::AttentionInkLocal(_) => attention::InkLocal::NAME,
            Launch::AttentionInkGlobal(_) => attention::InkGlobal::NAME,
            Launch::AttentionRoundEight(_) => attention::RoundEight::NAME,
            Launch::AttentionRoundsEight(_) => attention::RoundsEight::NAME,
            Launch::AttentionKeepEight(_) => attention::KeepEight::NAME,
            Launch::AttentionPromptEight(_) => attention::PromptEight::NAME,
            Launch::DraftTap(_) => draft::Tap::NAME,
            Launch::DraftFollow(_) => draft::Follow::NAME,
            Launch::DraftShift(_) => draft::Shift::NAME,
            Launch::DraftFeatures(_) => draft::Features::NAME,
            Launch::DraftRemember(_) => draft::Remember::NAME,
            Launch::DraftBegin(_) => draft::Begin::NAME,
            Launch::DraftShiftEight(_) => draft::ShiftEight::NAME,
            Launch::DraftProject(_) => draft::Project::NAME,
            Launch::DraftFilter(_) => draft::Filter::NAME,
            Launch::DraftJoin(_) => draft::Join::NAME,
            Launch::DraftProduct(_) => draft::Product::NAME,
            Launch::DraftTurn(_) => draft::Turn::NAME,
            Launch::DraftLook(_) => draft::Look::NAME,
            Launch::DraftCollect(_) => draft::Collect::NAME,
            Launch::DraftMasks(_) => draft::Masks::NAME,
            Launch::DraftLists(_) => draft::Lists::NAME,
            Launch::DraftRank(_) => draft::Rank::NAME,
            Launch::DraftEdges(_) => draft::Edges::NAME,
            Launch::DraftPropose(_) => draft::Propose::NAME,
            Launch::DraftSizedTap(_) => draft::SizedTap::NAME,
            Launch::DraftSizedTapTen(_) => draft::SizedTapTen::NAME,
            Launch::DraftHalfFeatures(_) => draft::HalfFeatures::NAME,
            Launch::DraftHalfFeaturesTen(_) => draft::HalfFeaturesTen::NAME,
            Launch::DraftSizedFilter(_) => draft::SizedFilter::NAME,
            Launch::DraftSizedTurn(_) => draft::SizedTurn::NAME,
            Launch::DraftSizedLists(_) => draft::SizedLists::NAME,
            Launch::DraftSizedRank(_) => draft::SizedRank::NAME,
            Launch::DraftSizedEdges(_) => draft::SizedEdges::NAME,
            Launch::DraftPair(_) => draft::Pair::NAME,
            Launch::DraftPrior(_) => draft::Prior::NAME,
            Launch::DraftBranch(_) => draft::Branch::NAME,
            Launch::DraftResidual(_) => draft::Residual::NAME,
            Launch::DraftSparkVerify(_) => draft::SparkVerify::NAME,
            Launch::DraftSparkVerifyFour(_) => draft::SparkVerifyFour::NAME,
            Launch::DraftSparkAttend(_) => draft::SparkAttend::NAME,
            Launch::DraftSparkAttendMany(_) => draft::SparkAttendMany::NAME,
            Launch::DraftSparkContext(_) => draft::SparkContext::NAME,
            Launch::DraftSparkContextMany(_) => draft::SparkContextMany::NAME,
            Launch::DraftSparkHead(_) => draft::SparkHead::NAME,
            Launch::DraftSparkChain(_) => draft::SparkChain::NAME,
            Launch::DraftSparkChainFour(_) => draft::SparkChainFour::NAME,
            Launch::DraftSparkChainFourMany(_) => draft::SparkChainFourMany::NAME,
            Launch::DraftSparkDraw(_) => draft::SparkDraw::NAME,
            Launch::DraftSparkWeigh(_) => draft::SparkWeigh::NAME,
            Launch::DraftSparkLast(_) => draft::SparkLast::NAME,
            Launch::DraftSparkDrawFour(_) => draft::SparkDrawFour::NAME,
            Launch::DraftSparkWeighFour(_) => draft::SparkWeighFour::NAME,
            Launch::DraftSparkLastFour(_) => draft::SparkLastFour::NAME,
            Launch::DraftSparkOpen(_) => draft::SparkOpen::NAME,
            Launch::DraftSparkOpenMany(_) => draft::SparkOpenMany::NAME,
            Launch::DraftSparkUp(_) => draft::SparkUp::NAME,
            Launch::DraftSparkUpMany(_) => draft::SparkUpMany::NAME,
            Launch::DraftSparkDown(_) => draft::SparkDown::NAME,
            Launch::DraftSparkDownMany(_) => draft::SparkDownMany::NAME,
            Launch::DraftSparkSettle(_) => draft::SparkSettle::NAME,
            Launch::DraftSparkSettleMany(_) => draft::SparkSettleMany::NAME,
            Launch::DraftVerify(_) => draft::Verify::NAME,
            Launch::DraftContext(_) => draft::Context::NAME,
            Launch::DraftMarkov(_) => draft::Markov::NAME,
            Launch::DraftQwenHead(_) => draft::QwenHead::NAME,
            Launch::DraftQwenHistory(_) => draft::QwenHistory::NAME,
            Launch::DraftDenseSeed(_) => draft::DenseSeed::NAME,
            Launch::DraftDenseJoin(_) => draft::DenseJoin::NAME,
            Launch::DraftDenseKeep(_) => draft::DenseKeep::NAME,
            Launch::DraftDenseKeepFour(_) => draft::DenseKeepFour::NAME,
            Launch::DraftCausal(_) => draft::Causal::NAME,
            Launch::DraftQwenPast(_) => draft::QwenPast::NAME,
            Launch::DraftQwenPastOne(_) => draft::QwenPastOne::NAME,
            Launch::DraftQwenPastTen(_) => draft::QwenPastTen::NAME,
            Launch::DraftQwenPastTenOne(_) => draft::QwenPastTenOne::NAME,
            Launch::DraftQwenBlock(_) => draft::QwenBlock::NAME,
            Launch::DraftQwenBlockOne(_) => draft::QwenBlockOne::NAME,
            Launch::DraftQwenBlockFour(_) => draft::QwenBlockFour::NAME,
            Launch::DraftQwenBlockFourOne(_) => draft::QwenBlockFourOne::NAME,
            Launch::DraftQwenRings(_) => draft::QwenRings::NAME,
            Launch::DraftChain(_) => draft::Chain::NAME,
            Launch::DraftSparkStamp(_) => draft::SparkStamp::NAME,
            Launch::DraftSparkConfirm(_) => draft::SparkConfirm::NAME,
            Launch::DraftSparkConfirmWide(_) => draft::SparkConfirmWide::NAME,
            Launch::DraftSparkFlat(_) => draft::SparkFlat::NAME,
            Launch::DraftSparkNote(_) => draft::SparkNote::NAME,
            Launch::DraftSparkLogits(_) => draft::SparkLogits::NAME,
            Launch::DraftSparkPanel(_) => draft::SparkPanel::NAME,
            Launch::DraftSparkScan(_) => draft::SparkScan::NAME,
            Launch::DraftSparkSift(_) => draft::SparkSift::NAME,
            Launch::DraftSparkFlatHead(_) => draft::SparkFlatHead::NAME,
            Launch::DraftSparkFlatHeadMulti(_) => draft::SparkFlatHeadMulti::NAME,
            Launch::DraftSparkScanMany(_) => draft::SparkScanMany::NAME,
            Launch::DraftSparkChainHeadMulti(_) => draft::SparkChainHeadMulti::NAME,
            Launch::DraftSparkSiftConfirm(_) => draft::SparkSiftConfirm::NAME,
            Launch::DraftSparkSiftConfirmMany(_) => draft::SparkSiftConfirmMany::NAME,
            Launch::DraftNanoKeys(_) => draft::NanoKeys::NAME,
            Launch::DraftNanoSearch(_) => draft::NanoSearch::NAME,
            Launch::DraftQwenScreen(_) => draft::QwenScreen::NAME,
            Launch::DraftQwenJoin(_) => draft::QwenJoin::NAME,
            Launch::DraftQwenPick(_) => draft::QwenPick::NAME,
            Launch::DraftQwenPickOne(_) => draft::QwenPickOne::NAME,
            Launch::DraftBeginHalf(_) => draft::BeginHalf::NAME,
            Launch::DrawTiles(_) => draw::Tiles::NAME,
            Launch::DrawChoose(_) => draw::Choose::NAME,
            Launch::DrawPick(_) => draw::Pick::NAME,
            Launch::DrawAdjust(_) => draw::Adjust::NAME,
            Launch::DrawMask(_) => draw::Mask::NAME,
            Launch::DrawLogprobs(_) => draw::Logprobs::NAME,
            Launch::ExpertsRoute(_) => experts::Route::NAME,
            Launch::ExpertsSkinny(_) => experts::Skinny::NAME,
            Launch::ExpertsShared(_) => experts::Shared::NAME,
            Launch::ExpertsDirect(_) => experts::Direct::NAME,
            Launch::ExpertsSquared(_) => experts::Squared::NAME,
            Launch::ExpertsNanoReadJoin(_) => experts::NanoReadJoin::NAME,
            Launch::ExpertsNanoReadTail(_) => experts::NanoReadTail::NAME,
            Launch::ExpertsNanoReadDown(_) => experts::NanoReadDown::NAME,
            Launch::ExpertsNanoReadLinear(_) => experts::NanoReadLinear::NAME,
            Launch::ExpertsNanoReadRouter(_) => experts::NanoReadRouter::NAME,
            Launch::ExpertsChooseTen(_) => experts::ChooseTen::NAME,
            Launch::ExpertsLatent(_) => experts::Latent::NAME,
            Launch::ExpertsNanoReadBeside(_) => experts::NanoReadBeside::NAME,
            Launch::ExpertsNanoPassMix(_) => experts::NanoPassMix::NAME,
            Launch::ExpertsNanoRead(_) => experts::NanoRead::NAME,
            Launch::ExpertsRankSlots(_) => experts::RankSlots::NAME,
            Launch::ExpertsBank(_) => experts::Bank::NAME,
            Launch::ExpertsSixMoe(_) => experts::SixMoe::NAME,
            Launch::ExpertsSixBalance(_) => experts::SixBalance::NAME,
            Launch::ExpertsEightMoe(_) => experts::EightMoe::NAME,
            Launch::ExpertsEightBalance(_) => experts::EightBalance::NAME,
            Launch::ExpertsFlashRead(_) => experts::FlashRead::NAME,
            Launch::ExpertsFlashThird(_) => experts::FlashThird::NAME,
            Launch::ExpertsFlashAct(_) => experts::FlashAct::NAME,
            Launch::ExpertsFlashJoin(_) => experts::FlashJoin::NAME,
            Launch::ExpertsFlashJoinPost(_) => experts::FlashJoinPost::NAME,
            Launch::ExpertsQwenRoute(_) => experts::QwenRoute::NAME,
            Launch::ExpertsQwenSend(_) => experts::QwenSend::NAME,
            Launch::ExpertsQwenMoe(_) => experts::QwenMoe::NAME,
            Launch::ExpertsQwenMoeOne(_) => experts::QwenMoeOne::NAME,
            Launch::ExpertsQwenMoeTwelveOne(_) => experts::QwenMoeTwelveOne::NAME,
            Launch::ExpertsQwenWideOne(_) => experts::QwenWideOne::NAME,
            Launch::ExpertsQwenWideTwelveOne(_) => experts::QwenWideTwelveOne::NAME,
            Launch::ExpertsQwenPostOne(_) => experts::QwenPostOne::NAME,
            Launch::ExpertsFlashLogits(_) => experts::FlashLogits::NAME,
            Launch::ExpertsFlashChoose(_) => experts::FlashChoose::NAME,
            Launch::ExpertsQwenLongRoute(_) => experts::QwenLongRoute::NAME,
            Launch::ExpertsQwenRows(_) => experts::QwenRows::NAME,
            Launch::ExpertsQwenRowsOne(_) => experts::QwenRowsOne::NAME,
            Launch::ExpertsQwenSharedOne(_) => experts::QwenSharedOne::NAME,
            Launch::ExpertsQwenShortGate(_) => experts::QwenShortGate::NAME,
            Launch::ExpertsPlacedSix(_) => experts::PlacedSix::NAME,
            Launch::ExpertsPlacedRead(_) => experts::PlacedRead::NAME,
            Launch::ExpertsKeep(_) => experts::Keep::NAME,
            Launch::ExpertsKeepSix(_) => experts::KeepSix::NAME,
            Launch::ExpertsForget(_) => experts::Forget::NAME,
            Launch::ExpertsTimeRead(_) => experts::TimeRead::NAME,
            Launch::ExpertsSplitRead(_) => experts::SplitRead::NAME,
            Launch::ExpertsPrefetchRead(_) => experts::PrefetchRead::NAME,
            Launch::ExpertsSplitSweep(_) => experts::SplitSweep::NAME,
            Launch::ExpertsSweepSend(_) => experts::SweepSend::NAME,
            Launch::ExpertsSweepSum(_) => experts::SweepSum::NAME,
            Launch::ExpertsBankChoose(_) => experts::BankChoose::NAME,
            Launch::ExpertsRefill(_) => experts::Refill::NAME,
            Launch::ExpertsBankBring(_) => experts::BankBring::NAME,
            Launch::ExpertsBankRest(_) => experts::BankRest::NAME,
            Launch::ExpertsBankGate(_) => experts::BankGate::NAME,
            Launch::ExpertsBankDown(_) => experts::BankDown::NAME,
            Launch::ExpertsBankKeep(_) => experts::BankKeep::NAME,
            Launch::ExpertsSweepPost(_) => experts::SweepPost::NAME,
            Launch::ExpertsHostSix(_) => experts::HostSix::NAME,
            Launch::ExpertsHostPost(_) => experts::HostPost::NAME,
            Launch::ExpertsHostSum(_) => experts::HostSum::NAME,
            Launch::ExpertsExl3Read(_) => experts::Exl3Read::NAME,
            Launch::ExpertsMixedRead(_) => experts::MixedRead::NAME,
            Launch::ExpertsCrewSix(_) => experts::CrewSix::NAME,
            Launch::ExpertsCrewEight(_) => experts::CrewEight::NAME,
            Launch::HeadCapped(_) => head::Capped::NAME,
            Launch::HeadGreedyHalf(_) => head::GreedyHalf::NAME,
            Launch::HeadShortlist(_) => head::Shortlist::NAME,
            Launch::HeadGuess(_) => head::Guess::NAME,
            Launch::HeadWinner(_) => head::Winner::NAME,
            Launch::HeadScan(_) => head::Scan::NAME,
            Launch::HeadNanoSift(_) => head::NanoSift::NAME,
            Launch::HeadQwenSift(_) => head::QwenSift::NAME,
            Launch::HeadQwenSiftOne(_) => head::QwenSiftOne::NAME,
            Launch::HeadQwenSiftWideOne(_) => head::QwenSiftWideOne::NAME,
            Launch::LinksAttend(_) => links::Attend::NAME,
            Launch::LinksSum(_) => links::Sum::NAME,
            Launch::LinksSumRows(_) => links::SumRows::NAME,
            Launch::LinksSumPosted(_) => links::SumPosted::NAME,
            Launch::LinksSandwich(_) => links::Sandwich::NAME,
            Launch::LinksFinish(_) => links::Finish::NAME,
            Launch::LinksKeep(_) => links::Keep::NAME,
            Launch::LinksInlet(_) => links::Inlet::NAME,
            Launch::LinksOutlet(_) => links::Outlet::NAME,
            Launch::LinksBest(_) => links::Best::NAME,
            Launch::LinksTiles(_) => links::Tiles::NAME,
            Launch::LinksScores(_) => links::Scores::NAME,
            Launch::LinksTable(_) => links::Table::NAME,
            Launch::LinksShift(_) => links::Shift::NAME,
            Launch::LinksRemember(_) => links::Remember::NAME,
            Launch::LinksLook(_) => links::Look::NAME,
            Launch::LinksRank(_) => links::Rank::NAME,
            Launch::LinksPropose(_) => links::Propose::NAME,
            Launch::LinksStage(_) => links::Stage::NAME,
            Launch::LinksReceipt(_) => links::Receipt::NAME,
            Launch::LinksStageEight(_) => links::StageEight::NAME,
            Launch::LinksReceiptMulti(_) => links::ReceiptMulti::NAME,
            Launch::LinksDeal(_) => links::Deal::NAME,
            Launch::LinksOwn(_) => links::Own::NAME,
            Launch::LinksSpread(_) => links::Spread::NAME,
            Launch::LinksTap(_) => links::Tap::NAME,
            Launch::LinksFeatures(_) => links::Features::NAME,
            Launch::LinksQwenSum(_) => links::QwenSum::NAME,
            Launch::LinksQwenBest(_) => links::QwenBest::NAME,
            Launch::LinksQwenScores(_) => links::QwenScores::NAME,
            Launch::LinksNanoWide(_) => links::NanoWide::NAME,
            Launch::LinksNanoLatent(_) => links::NanoLatent::NAME,
            Launch::LinksCarry(_) => links::Carry::NAME,
            Launch::LinksSixSettle(_) => links::SixSettle::NAME,
            Launch::LinksHostSettle(_) => links::HostSettle::NAME,
            Launch::LinksSixGather(_) => links::SixGather::NAME,
            Launch::LinksSixSettleTap(_) => links::SixSettleTap::NAME,
            Launch::LinksHostSettleTap(_) => links::HostSettleTap::NAME,
            Launch::LinksEightSettle(_) => links::EightSettle::NAME,
            Launch::LinksEightSettleTap(_) => links::EightSettleTap::NAME,
            Launch::LinksEightGather(_) => links::EightGather::NAME,
            Launch::LinksQwenOut(_) => links::QwenOut::NAME,
            Launch::LinksShuttle(_) => links::Shuttle::NAME,
            Launch::LinksQwenLongOut(_) => links::QwenLongOut::NAME,
            Launch::LinksQwenLongSend(_) => links::QwenLongSend::NAME,
            Launch::LinksQwenLongGather(_) => links::QwenLongGather::NAME,
            Launch::LinksQwenLongReduce(_) => links::QwenLongReduce::NAME,
            Launch::LinksQwenShareHeads(_) => links::QwenShareHeads::NAME,
            Launch::LinksQwenOwnHeads(_) => links::QwenOwnHeads::NAME,
            Launch::LinksQwenShareExperts(_) => links::QwenShareExperts::NAME,
            Launch::LinksQwenLongMix(_) => links::QwenLongMix::NAME,
            Launch::LinksQwenFirstMix(_) => links::QwenFirstMix::NAME,
            Launch::LinksQwenDelta(_) => links::QwenDelta::NAME,
            Launch::LinksQwenIndexed(_) => links::QwenIndexed::NAME,
            Launch::LinksQwenPackedOut(_) => links::QwenPackedOut::NAME,
            Launch::LinksQwenPick(_) => links::QwenPick::NAME,
            Launch::LinksQwenLexicalGather(_) => links::QwenLexicalGather::NAME,
            Launch::LinksQwenRank(_) => links::QwenRank::NAME,
            Launch::LinksQwenProject(_) => links::QwenProject::NAME,
            Launch::LinksInkMix(_) => links::InkMix::NAME,
            Launch::LinksInkExit16(_) => links::InkExit16::NAME,
            Launch::LinksInkExit32(_) => links::InkExit32::NAME,
            Launch::LinksInkExit47(_) => links::InkExit47::NAME,
            Launch::LinksTwelve(_) => links::Twelve::NAME,
            Launch::LinksAttendEight(_) => links::AttendEight::NAME,
            Launch::MultiplyPlain(_) => multiply::Plain::NAME,
            Launch::MultiplySplit(_) => multiply::Split::NAME,
            Launch::MultiplySilu(_) => multiply::Silu::NAME,
            Launch::MultiplyTallPlain(_) => multiply::TallPlain::NAME,
            Launch::MultiplyTallSplit(_) => multiply::TallSplit::NAME,
            Launch::MultiplyTallSilu(_) => multiply::TallSilu::NAME,
            Launch::MultiplyLtPlain(_) => multiply::LtPlain::NAME,
            Launch::MultiplyLtSplit(_) => multiply::LtSplit::NAME,
            Launch::MultiplyLtSilu(_) => multiply::LtSilu::NAME,
            Launch::MultiplyTallTaps(_) => multiply::TallTaps::NAME,
            Launch::MultiplyNanoPanel(_) => multiply::NanoPanel::NAME,
            Launch::MultiplyHalfRows(_) => multiply::HalfRows::NAME,
            Launch::MultiplyQpn8(_) => multiply::Qpn8::NAME,
            Launch::MultiplyInkOpenLocal(_) => multiply::InkOpenLocal::NAME,
            Launch::MultiplyInkOpenGlobal(_) => multiply::InkOpenGlobal::NAME,
            Launch::MultiplyInkOpenOut(_) => multiply::InkOpenOut::NAME,
            Launch::MultiplyInkWide(_) => multiply::InkWide::NAME,
            Launch::MultiplyTwelvePlain(_) => multiply::TwelvePlain::NAME,
            Launch::MultiplyTwelveSplit(_) => multiply::TwelveSplit::NAME,
            Launch::MultiplyTwelveSilu(_) => multiply::TwelveSilu::NAME,
            Launch::MultiplyTwelveDeal(_) => multiply::TwelveDeal::NAME,
            Launch::MultiplyTwelveRows(_) => multiply::TwelveRows::NAME,
            Launch::NormFirst(_) => norm::First::NAME,
            Launch::NormSandwich(_) => norm::Sandwich::NAME,
            Launch::NormRms(_) => norm::Rms::NAME,
            Launch::NormFirstHalf(_) => norm::FirstHalf::NAME,
            Launch::RoundWalk(_) => round::Walk::NAME,
            Launch::RoundQwen(_) => round::Qwen::NAME,
            Launch::RoundQwenCards(_) => round::QwenCards::NAME,
            Launch::RoundNano(_) => round::Nano::NAME,
            Launch::RoundNanoDraft(_) => round::NanoDraft::NAME,
            Launch::RoundQwenLayers(_) => round::QwenLayers::NAME,
            Launch::RoundQwenLayersOne(_) => round::QwenLayersOne::NAME,
            Launch::RoundQwenLayersTwelveOne(_) => round::QwenLayersTwelveOne::NAME,
            Launch::StateExpand(_) => state::Expand::NAME,
            Launch::StateMix(_) => state::Mix::NAME,
            Launch::StateInject(_) => state::Inject::NAME,
            Launch::StateLexical(_) => state::Lexical::NAME,
            Launch::StateDelta(_) => state::Delta::NAME,
            Launch::StateAddMix(_) => state::AddMix::NAME,
            Launch::StateTriple(_) => state::Triple::NAME,
            Launch::StateReadThree(_) => state::ReadThree::NAME,
            Launch::StateWriteThree(_) => state::WriteThree::NAME,
            Launch::StateNanoReadLatent(_) => state::NanoReadLatent::NAME,
            Launch::StateNanoReadOwn(_) => state::NanoReadOwn::NAME,
            Launch::StateNanoBetween(_) => state::NanoBetween::NAME,
            Launch::StateNanoWords(_) => state::NanoWords::NAME,
            Launch::StateNanoFinal(_) => state::NanoFinal::NAME,
            Launch::StateNanoReadShare(_) => state::NanoReadShare::NAME,
            Launch::StateNanoReadUp(_) => state::NanoReadUp::NAME,
            Launch::StateNanoReadRows(_) => state::NanoReadRows::NAME,
            Launch::StateNanoReadWide(_) => state::NanoReadWide::NAME,
            Launch::StateNanoRead(_) => state::NanoRead::NAME,
            Launch::StateGdp(_) => state::Gdp::NAME,
            Launch::StateSeed(_) => state::Seed::NAME,
            Launch::StateSeedStamp(_) => state::SeedStamp::NAME,
            Launch::StateSeedStampMany(_) => state::SeedStampMany::NAME,
            Launch::StateEngram(_) => state::Engram::NAME,
            Launch::StateEngramRows(_) => state::EngramRows::NAME,
            Launch::StateEngramGate(_) => state::EngramGate::NAME,
            Launch::StateEngramRows8(_) => state::EngramRows8::NAME,
            Launch::StateEngramGate8(_) => state::EngramGate8::NAME,
            Launch::StateSinkhorn(_) => state::Sinkhorn::NAME,
            Launch::StateTransport(_) => state::Transport::NAME,
            Launch::StateTap(_) => state::Tap::NAME,
            Launch::StateDeltaProject(_) => state::DeltaProject::NAME,
            Launch::StateDeltaPart(_) => state::DeltaPart::NAME,
            Launch::StateQwenMix(_) => state::QwenMix::NAME,
            Launch::StateQwenMixer(_) => state::QwenMixer::NAME,
            Launch::StateQwenDelta(_) => state::QwenDelta::NAME,
            Launch::StateQwenFeatures(_) => state::QwenFeatures::NAME,
            Launch::StateQwenLexed(_) => state::QwenLexed::NAME,
            Launch::StateQwenSettle(_) => state::QwenSettle::NAME,
            Launch::StateQwenMixerOne(_) => state::QwenMixerOne::NAME,
            Launch::StateQwenMixerTwelveOne(_) => state::QwenMixerTwelveOne::NAME,
            Launch::StateQwenDeltaOne(_) => state::QwenDeltaOne::NAME,
            Launch::StateQwenDeltaTwelveOne(_) => state::QwenDeltaTwelveOne::NAME,
            Launch::StateQwenDeltaWideTwelveOne(_) => state::QwenDeltaWideTwelveOne::NAME,
            Launch::StateQwenOpenTwelve(_) => state::QwenOpenTwelve::NAME,
            Launch::StateQwenSettleOne(_) => state::QwenSettleOne::NAME,
            Launch::StateQwenFeaturesOne(_) => state::QwenFeaturesOne::NAME,
            Launch::StateQwenLexedOne(_) => state::QwenLexedOne::NAME,
            Launch::StateQwenLexical(_) => state::QwenLexical::NAME,
            Launch::StateFlashReadRows(_) => state::FlashReadRows::NAME,
            Launch::StateFlashReadGate(_) => state::FlashReadGate::NAME,
            Launch::StateFlashReadFold(_) => state::FlashReadFold::NAME,
            Launch::StateFlashReadUpdate(_) => state::FlashReadUpdate::NAME,
            Launch::StateFlashReadMix(_) => state::FlashReadMix::NAME,
            Launch::StateFlashReadPost(_) => state::FlashReadPost::NAME,
            Launch::StateFlashReadWrite(_) => state::FlashReadWrite::NAME,
            Launch::StateFlashReadTap(_) => state::FlashReadTap::NAME,
            Launch::StateQwenLongDelta(_) => state::QwenLongDelta::NAME,
            Launch::StateQwenLongLexical(_) => state::QwenLongLexical::NAME,
            Launch::StateM8(_) => state::M8::NAME,
            Launch::StateAddM8(_) => state::AddM8::NAME,
            Launch::StateQwenM8(_) => state::QwenM8::NAME,
            Launch::StateQwenTurnDelta(_) => state::QwenTurnDelta::NAME,
            Launch::StateQwenTurnLexical(_) => state::QwenTurnLexical::NAME,
            Launch::StateQwenBlockDelta(_) => state::QwenBlockDelta::NAME,
            Launch::StateQwenBlockDeltaOne(_) => state::QwenBlockDeltaOne::NAME,
            Launch::StateQwenBlockInner(_) => state::QwenBlockInner::NAME,
            Launch::StateQwenGather(_) => state::QwenGather::NAME,
            Launch::StateQwenNgram(_) => state::QwenNgram::NAME,
            Launch::StateQwenConvolve(_) => state::QwenConvolve::NAME,
            Launch::VisionPatch(_) => vision::Patch::NAME,
            Launch::VisionDense(_) => vision::Dense::NAME,
            Launch::VisionStart(_) => vision::Start::NAME,
            Launch::VisionCenter(_) => vision::Center::NAME,
            Launch::VisionTurn(_) => vision::Turn::NAME,
            Launch::VisionAttend(_) => vision::Attend::NAME,
            Launch::VisionAdd(_) => vision::Add::NAME,
            Launch::VisionGelu(_) => vision::Gelu::NAME,
            Launch::VisionShuffle(_) => vision::Shuffle::NAME,
            Launch::VisionPut(_) => vision::Put::NAME,
            Launch::VisionFlashPatch(_) => vision::FlashPatch::NAME,
            Launch::VisionFlashCenter(_) => vision::FlashCenter::NAME,
            Launch::VisionFlashSplit(_) => vision::FlashSplit::NAME,
            Launch::VisionFlashAttend(_) => vision::FlashAttend::NAME,
            Launch::VisionFlashAdd(_) => vision::FlashAdd::NAME,
            Launch::VisionFlashGate(_) => vision::FlashGate::NAME,
            Launch::VisionFlashCells(_) => vision::FlashCells::NAME,
            Launch::VisionFlashWiden(_) => vision::FlashWiden::NAME,
            Launch::VisionFlashRows(_) => vision::FlashRows::NAME,
            Launch::VisionFlashFrame(_) => vision::FlashFrame::NAME,
            Launch::VisionFlashOver(_) => vision::FlashOver::NAME,
            Launch::VisionQwenPatch(_) => vision::QwenPatch::NAME,
            Launch::VisionQwenCenter(_) => vision::QwenCenter::NAME,
            Launch::VisionQwenDense(_) => vision::QwenDense::NAME,
            Launch::VisionQwenTurn(_) => vision::QwenTurn::NAME,
            Launch::VisionQwenAttend(_) => vision::QwenAttend::NAME,
            Launch::VisionQwenAdd(_) => vision::QwenAdd::NAME,
            Launch::VisionQwenOver(_) => vision::QwenOver::NAME,
        }
    }
    pub fn check(&self) -> Result<(), String> {
        match self {
            Launch::AttentionRoundWindow(door) => door.check(),
            Launch::AttentionRoundAll(door) => door.check(),
            Launch::AttentionRoundsWindow(door) => door.check(),
            Launch::AttentionRoundsAll(door) => door.check(),
            Launch::AttentionKeepWindow(door) => door.check(),
            Launch::AttentionKeepAll(door) => door.check(),
            Launch::AttentionPromptWindow(door) => door.check(),
            Launch::AttentionPromptAll(door) => door.check(),
            Launch::AttentionIndexed(door) => door.check(),
            Launch::AttentionIndexKeys(door) => door.check(),
            Launch::AttentionNanoRead(door) => door.check(),
            Launch::AttentionNanoReadRaw(door) => door.check(),
            Launch::AttentionNanoReadTp(door) => door.check(),
            Launch::AttentionNanoReadRank(door) => door.check(),
            Launch::AttentionNanoReadLong(door) => door.check(),
            Launch::AttentionNanoPass(door) => door.check(),
            Launch::AttentionNanoPassAsks(door) => door.check(),
            Launch::AttentionSparseMqa(door) => door.check(),
            Launch::AttentionLatentAsk(door) => door.check(),
            Launch::AttentionLatentRoundAsk(door) => door.check(),
            Launch::AttentionLatentPromptAsk(door) => door.check(),
            Launch::AttentionLatentSplit(door) => door.check(),
            Launch::AttentionLatentQuery(door) => door.check(),
            Launch::AttentionLatentQueries(door) => door.check(),
            Launch::AttentionLatentGroups(door) => door.check(),
            Launch::AttentionLatentBack(door) => door.check(),
            Launch::AttentionLatentEngram(door) => door.check(),
            Launch::AttentionEightSplit(door) => door.check(),
            Launch::AttentionEightSolo(door) => door.check(),
            Launch::AttentionEightQuery(door) => door.check(),
            Launch::AttentionEightGroups(door) => door.check(),
            Launch::AttentionEightBack(door) => door.check(),
            Launch::AttentionEightEngram(door) => door.check(),
            Launch::AttentionLatentPair(door) => door.check(),
            Launch::AttentionLatentSingle(door) => door.check(),
            Launch::AttentionLatentPromptPair(door) => door.check(),
            Launch::AttentionLatentPromptSingle(door) => door.check(),
            Launch::AttentionLatentStore(door) => door.check(),
            Launch::AttentionLatentNear(door) => door.check(),
            Launch::AttentionLatentRead(door) => door.check(),
            Launch::AttentionLatentSeek(door) => door.check(),
            Launch::AttentionLatentOwn(door) => door.check(),
            Launch::AttentionLatentSend(door) => door.check(),
            Launch::AttentionLatentContend(door) => door.check(),
            Launch::AttentionLatentBest(door) => door.check(),
            Launch::AttentionLatentBestRemap(door) => door.check(),
            Launch::AttentionLatentWide(door) => door.check(),
            Launch::AttentionLatentNorm128(door) => door.check(),
            Launch::AttentionLatentNorm512(door) => door.check(),
            Launch::AttentionLatentNorm1280(door) => door.check(),
            Launch::AttentionLatentWindow(door) => door.check(),
            Launch::AttentionLatentFew(door) => door.check(),
            Launch::AttentionLatentScores(door) => door.check(),
            Launch::AttentionLatentValues(door) => door.check(),
            Launch::AttentionLatentPublish(door) => door.check(),
            Launch::AttentionLatentClear(door) => door.check(),
            Launch::AttentionLatentHigh(door) => door.check(),
            Launch::AttentionLatentLow(door) => door.check(),
            Launch::AttentionLatentCounts(door) => door.check(),
            Launch::AttentionLatentPick(door) => door.check(),
            Launch::AttentionLatentPack(door) => door.check(),
            Launch::AttentionLatentPlace(door) => door.check(),
            Launch::AttentionLatentPush(door) => door.check(),
            Launch::AttentionLatentTake(door) => door.check(),
            Launch::AttentionLatentLong(door) => door.check(),
            Launch::AttentionLatentCut(door) => door.check(),
            Launch::AttentionLatentBlocks(door) => door.check(),
            Launch::AttentionLatentRefine(door) => door.check(),
            Launch::AttentionLatentFp8(door) => door.check(),
            Launch::AttentionLatentWindow32(door) => door.check(),
            Launch::AttentionLatentValues32(door) => door.check(),
            Launch::AttentionLatent(door) => door.check(),
            Launch::AttentionCompress(door) => door.check(),
            Launch::AttentionSelect(door) => door.check(),
            Launch::AttentionAttend(door) => door.check(),
            Launch::AttentionLatentFrame(door) => door.check(),
            Launch::AttentionLatentScan(door) => door.check(),
            Launch::AttentionLatentSum(door) => door.check(),
            Launch::AttentionLatentPost(door) => door.check(),
            Launch::AttentionLatentRemap(door) => door.check(),
            Launch::AttentionLatentMixed(door) => door.check(),
            Launch::AttentionEightMixed(door) => door.check(),
            Launch::AttentionEightNear(door) => door.check(),
            Launch::AttentionLatentAttend(door) => door.check(),
            Launch::AttentionLatentRaw(door) => door.check(),
            Launch::AttentionLatentClock(door) => door.check(),
            Launch::AttentionEightClock(door) => door.check(),
            Launch::AttentionLatentFinish(door) => door.check(),
            Launch::AttentionLatentSolo(door) => door.check(),
            Launch::AttentionLatentReset(door) => door.check(),
            Launch::AttentionLatentAppend(door) => door.check(),
            Launch::AttentionLatentSeekMixed(door) => door.check(),
            Launch::AttentionLatentIndexClock(door) => door.check(),
            Launch::AttentionEightIndexAsk(door) => door.check(),
            Launch::AttentionLatentShare(door) => door.check(),
            Launch::AttentionLatentShort(door) => door.check(),
            Launch::AttentionEightSeekMixed(door) => door.check(),
            Launch::AttentionEightOwn(door) => door.check(),
            Launch::AttentionEightShare(door) => door.check(),
            Launch::AttentionEightSend(door) => door.check(),
            Launch::AttentionEightContend(door) => door.check(),
            Launch::AttentionEightBest(door) => door.check(),
            Launch::AttentionEightWide(door) => door.check(),
            Launch::AttentionEightShort(door) => door.check(),
            Launch::AttentionLatentClockBoth(door) => door.check(),
            Launch::AttentionLatentCompressPair(door) => door.check(),
            Launch::AttentionLatentCompressSingle(door) => door.check(),
            Launch::AttentionEightCompressPair(door) => door.check(),
            Launch::AttentionEightCompressSingle(door) => door.check(),
            Launch::AttentionLatentPrompt8(door) => door.check(),
            Launch::AttentionLatentPrompt5(door) => door.check(),
            Launch::AttentionIndexedProject(door) => door.check(),
            Launch::AttentionIndexedPart(door) => door.check(),
            Launch::AttentionQwenHeads(door) => door.check(),
            Launch::AttentionQwenHeadsOne(door) => door.check(),
            Launch::AttentionQwenHeadsTwelveOne(door) => door.check(),
            Launch::AttentionQwenHeadsWideOne(door) => door.check(),
            Launch::AttentionQwenHeadsWideTwelveOne(door) => door.check(),
            Launch::AttentionLatentPromptSplit(door) => door.check(),
            Launch::AttentionLatentPromptRead(door) => door.check(),
            Launch::AttentionLatentPromptHot(door) => door.check(),
            Launch::AttentionLatentPromptKeys(door) => door.check(),
            Launch::AttentionLatentPromptPlace(door) => door.check(),
            Launch::AttentionLatentPromptSpread(door) => door.check(),
            Launch::AttentionLatentPromptScatter(door) => door.check(),
            Launch::AttentionLatentPromptMeet(door) => door.check(),
            Launch::AttentionLatentPromptProduct(door) => door.check(),
            Launch::AttentionLatentPromptOutput(door) => door.check(),
            Launch::AttentionLatentPromptDown(door) => door.check(),
            Launch::AttentionLatentPromptExpand(door) => door.check(),
            Launch::AttentionLatentPromptPush(door) => door.check(),
            Launch::AttentionLatentPromptTake(door) => door.check(),
            Launch::AttentionLatentPromptQueries(door) => door.check(),
            Launch::AttentionLatentPromptWeights(door) => door.check(),
            Launch::AttentionLatentPromptClock(door) => door.check(),
            Launch::AttentionQwenLongIndex(door) => door.check(),
            Launch::AttentionQwenLongInner(door) => door.check(),
            Launch::AttentionQwenLongIndexOne(door) => door.check(),
            Launch::AttentionInkTable(door) => door.check(),
            Launch::AttentionInkLocal(door) => door.check(),
            Launch::AttentionInkGlobal(door) => door.check(),
            Launch::AttentionRoundEight(door) => door.check(),
            Launch::AttentionRoundsEight(door) => door.check(),
            Launch::AttentionKeepEight(door) => door.check(),
            Launch::AttentionPromptEight(door) => door.check(),
            Launch::DraftTap(door) => door.check(),
            Launch::DraftFollow(door) => door.check(),
            Launch::DraftShift(door) => door.check(),
            Launch::DraftFeatures(door) => door.check(),
            Launch::DraftRemember(door) => door.check(),
            Launch::DraftBegin(door) => door.check(),
            Launch::DraftShiftEight(door) => door.check(),
            Launch::DraftProject(door) => door.check(),
            Launch::DraftFilter(door) => door.check(),
            Launch::DraftJoin(door) => door.check(),
            Launch::DraftProduct(door) => door.check(),
            Launch::DraftTurn(door) => door.check(),
            Launch::DraftLook(door) => door.check(),
            Launch::DraftCollect(door) => door.check(),
            Launch::DraftMasks(door) => door.check(),
            Launch::DraftLists(door) => door.check(),
            Launch::DraftRank(door) => door.check(),
            Launch::DraftEdges(door) => door.check(),
            Launch::DraftPropose(door) => door.check(),
            Launch::DraftSizedTap(door) => door.check(),
            Launch::DraftSizedTapTen(door) => door.check(),
            Launch::DraftHalfFeatures(door) => door.check(),
            Launch::DraftHalfFeaturesTen(door) => door.check(),
            Launch::DraftSizedFilter(door) => door.check(),
            Launch::DraftSizedTurn(door) => door.check(),
            Launch::DraftSizedLists(door) => door.check(),
            Launch::DraftSizedRank(door) => door.check(),
            Launch::DraftSizedEdges(door) => door.check(),
            Launch::DraftPair(door) => door.check(),
            Launch::DraftPrior(door) => door.check(),
            Launch::DraftBranch(door) => door.check(),
            Launch::DraftResidual(door) => door.check(),
            Launch::DraftSparkVerify(door) => door.check(),
            Launch::DraftSparkVerifyFour(door) => door.check(),
            Launch::DraftSparkAttend(door) => door.check(),
            Launch::DraftSparkAttendMany(door) => door.check(),
            Launch::DraftSparkContext(door) => door.check(),
            Launch::DraftSparkContextMany(door) => door.check(),
            Launch::DraftSparkHead(door) => door.check(),
            Launch::DraftSparkChain(door) => door.check(),
            Launch::DraftSparkChainFour(door) => door.check(),
            Launch::DraftSparkChainFourMany(door) => door.check(),
            Launch::DraftSparkDraw(door) => door.check(),
            Launch::DraftSparkWeigh(door) => door.check(),
            Launch::DraftSparkLast(door) => door.check(),
            Launch::DraftSparkDrawFour(door) => door.check(),
            Launch::DraftSparkWeighFour(door) => door.check(),
            Launch::DraftSparkLastFour(door) => door.check(),
            Launch::DraftSparkOpen(door) => door.check(),
            Launch::DraftSparkOpenMany(door) => door.check(),
            Launch::DraftSparkUp(door) => door.check(),
            Launch::DraftSparkUpMany(door) => door.check(),
            Launch::DraftSparkDown(door) => door.check(),
            Launch::DraftSparkDownMany(door) => door.check(),
            Launch::DraftSparkSettle(door) => door.check(),
            Launch::DraftSparkSettleMany(door) => door.check(),
            Launch::DraftVerify(door) => door.check(),
            Launch::DraftContext(door) => door.check(),
            Launch::DraftMarkov(door) => door.check(),
            Launch::DraftQwenHead(door) => door.check(),
            Launch::DraftQwenHistory(door) => door.check(),
            Launch::DraftDenseSeed(door) => door.check(),
            Launch::DraftDenseJoin(door) => door.check(),
            Launch::DraftDenseKeep(door) => door.check(),
            Launch::DraftDenseKeepFour(door) => door.check(),
            Launch::DraftCausal(door) => door.check(),
            Launch::DraftQwenPast(door) => door.check(),
            Launch::DraftQwenPastOne(door) => door.check(),
            Launch::DraftQwenPastTen(door) => door.check(),
            Launch::DraftQwenPastTenOne(door) => door.check(),
            Launch::DraftQwenBlock(door) => door.check(),
            Launch::DraftQwenBlockOne(door) => door.check(),
            Launch::DraftQwenBlockFour(door) => door.check(),
            Launch::DraftQwenBlockFourOne(door) => door.check(),
            Launch::DraftQwenRings(door) => door.check(),
            Launch::DraftChain(door) => door.check(),
            Launch::DraftSparkStamp(door) => door.check(),
            Launch::DraftSparkConfirm(door) => door.check(),
            Launch::DraftSparkConfirmWide(door) => door.check(),
            Launch::DraftSparkFlat(door) => door.check(),
            Launch::DraftSparkNote(door) => door.check(),
            Launch::DraftSparkLogits(door) => door.check(),
            Launch::DraftSparkPanel(door) => door.check(),
            Launch::DraftSparkScan(door) => door.check(),
            Launch::DraftSparkSift(door) => door.check(),
            Launch::DraftSparkFlatHead(door) => door.check(),
            Launch::DraftSparkFlatHeadMulti(door) => door.check(),
            Launch::DraftSparkScanMany(door) => door.check(),
            Launch::DraftSparkChainHeadMulti(door) => door.check(),
            Launch::DraftSparkSiftConfirm(door) => door.check(),
            Launch::DraftSparkSiftConfirmMany(door) => door.check(),
            Launch::DraftNanoKeys(door) => door.check(),
            Launch::DraftNanoSearch(door) => door.check(),
            Launch::DraftQwenScreen(door) => door.check(),
            Launch::DraftQwenJoin(door) => door.check(),
            Launch::DraftQwenPick(door) => door.check(),
            Launch::DraftQwenPickOne(door) => door.check(),
            Launch::DraftBeginHalf(door) => door.check(),
            Launch::DrawTiles(door) => door.check(),
            Launch::DrawChoose(door) => door.check(),
            Launch::DrawPick(door) => door.check(),
            Launch::DrawAdjust(door) => door.check(),
            Launch::DrawMask(door) => door.check(),
            Launch::DrawLogprobs(door) => door.check(),
            Launch::ExpertsRoute(door) => door.check(),
            Launch::ExpertsSkinny(door) => door.check(),
            Launch::ExpertsShared(door) => door.check(),
            Launch::ExpertsDirect(door) => door.check(),
            Launch::ExpertsSquared(door) => door.check(),
            Launch::ExpertsNanoReadJoin(door) => door.check(),
            Launch::ExpertsNanoReadTail(door) => door.check(),
            Launch::ExpertsNanoReadDown(door) => door.check(),
            Launch::ExpertsNanoReadLinear(door) => door.check(),
            Launch::ExpertsNanoReadRouter(door) => door.check(),
            Launch::ExpertsChooseTen(door) => door.check(),
            Launch::ExpertsLatent(door) => door.check(),
            Launch::ExpertsNanoReadBeside(door) => door.check(),
            Launch::ExpertsNanoPassMix(door) => door.check(),
            Launch::ExpertsNanoRead(door) => door.check(),
            Launch::ExpertsRankSlots(door) => door.check(),
            Launch::ExpertsBank(door) => door.check(),
            Launch::ExpertsSixMoe(door) => door.check(),
            Launch::ExpertsSixBalance(door) => door.check(),
            Launch::ExpertsEightMoe(door) => door.check(),
            Launch::ExpertsEightBalance(door) => door.check(),
            Launch::ExpertsFlashRead(door) => door.check(),
            Launch::ExpertsFlashThird(door) => door.check(),
            Launch::ExpertsFlashAct(door) => door.check(),
            Launch::ExpertsFlashJoin(door) => door.check(),
            Launch::ExpertsFlashJoinPost(door) => door.check(),
            Launch::ExpertsQwenRoute(door) => door.check(),
            Launch::ExpertsQwenSend(door) => door.check(),
            Launch::ExpertsQwenMoe(door) => door.check(),
            Launch::ExpertsQwenMoeOne(door) => door.check(),
            Launch::ExpertsQwenMoeTwelveOne(door) => door.check(),
            Launch::ExpertsQwenWideOne(door) => door.check(),
            Launch::ExpertsQwenWideTwelveOne(door) => door.check(),
            Launch::ExpertsQwenPostOne(door) => door.check(),
            Launch::ExpertsFlashLogits(door) => door.check(),
            Launch::ExpertsFlashChoose(door) => door.check(),
            Launch::ExpertsQwenLongRoute(door) => door.check(),
            Launch::ExpertsQwenRows(door) => door.check(),
            Launch::ExpertsQwenRowsOne(door) => door.check(),
            Launch::ExpertsQwenSharedOne(door) => door.check(),
            Launch::ExpertsQwenShortGate(door) => door.check(),
            Launch::ExpertsPlacedSix(door) => door.check(),
            Launch::ExpertsPlacedRead(door) => door.check(),
            Launch::ExpertsKeep(door) => door.check(),
            Launch::ExpertsKeepSix(door) => door.check(),
            Launch::ExpertsForget(door) => door.check(),
            Launch::ExpertsTimeRead(door) => door.check(),
            Launch::ExpertsSplitRead(door) => door.check(),
            Launch::ExpertsPrefetchRead(door) => door.check(),
            Launch::ExpertsSplitSweep(door) => door.check(),
            Launch::ExpertsSweepSend(door) => door.check(),
            Launch::ExpertsSweepSum(door) => door.check(),
            Launch::ExpertsBankChoose(door) => door.check(),
            Launch::ExpertsRefill(door) => door.check(),
            Launch::ExpertsBankBring(door) => door.check(),
            Launch::ExpertsBankRest(door) => door.check(),
            Launch::ExpertsBankGate(door) => door.check(),
            Launch::ExpertsBankDown(door) => door.check(),
            Launch::ExpertsBankKeep(door) => door.check(),
            Launch::ExpertsSweepPost(door) => door.check(),
            Launch::ExpertsHostSix(door) => door.check(),
            Launch::ExpertsHostPost(door) => door.check(),
            Launch::ExpertsHostSum(door) => door.check(),
            Launch::ExpertsExl3Read(door) => door.check(),
            Launch::ExpertsMixedRead(door) => door.check(),
            Launch::ExpertsCrewSix(door) => door.check(),
            Launch::ExpertsCrewEight(door) => door.check(),
            Launch::HeadCapped(door) => door.check(),
            Launch::HeadGreedyHalf(door) => door.check(),
            Launch::HeadShortlist(door) => door.check(),
            Launch::HeadGuess(door) => door.check(),
            Launch::HeadWinner(door) => door.check(),
            Launch::HeadScan(door) => door.check(),
            Launch::HeadNanoSift(door) => door.check(),
            Launch::HeadQwenSift(door) => door.check(),
            Launch::HeadQwenSiftOne(door) => door.check(),
            Launch::HeadQwenSiftWideOne(door) => door.check(),
            Launch::LinksAttend(door) => door.check(),
            Launch::LinksSum(door) => door.check(),
            Launch::LinksSumRows(door) => door.check(),
            Launch::LinksSumPosted(door) => door.check(),
            Launch::LinksSandwich(door) => door.check(),
            Launch::LinksFinish(door) => door.check(),
            Launch::LinksKeep(door) => door.check(),
            Launch::LinksInlet(door) => door.check(),
            Launch::LinksOutlet(door) => door.check(),
            Launch::LinksBest(door) => door.check(),
            Launch::LinksTiles(door) => door.check(),
            Launch::LinksScores(door) => door.check(),
            Launch::LinksTable(door) => door.check(),
            Launch::LinksShift(door) => door.check(),
            Launch::LinksRemember(door) => door.check(),
            Launch::LinksLook(door) => door.check(),
            Launch::LinksRank(door) => door.check(),
            Launch::LinksPropose(door) => door.check(),
            Launch::LinksStage(door) => door.check(),
            Launch::LinksReceipt(door) => door.check(),
            Launch::LinksStageEight(door) => door.check(),
            Launch::LinksReceiptMulti(door) => door.check(),
            Launch::LinksDeal(door) => door.check(),
            Launch::LinksOwn(door) => door.check(),
            Launch::LinksSpread(door) => door.check(),
            Launch::LinksTap(door) => door.check(),
            Launch::LinksFeatures(door) => door.check(),
            Launch::LinksQwenSum(door) => door.check(),
            Launch::LinksQwenBest(door) => door.check(),
            Launch::LinksQwenScores(door) => door.check(),
            Launch::LinksNanoWide(door) => door.check(),
            Launch::LinksNanoLatent(door) => door.check(),
            Launch::LinksCarry(door) => door.check(),
            Launch::LinksSixSettle(door) => door.check(),
            Launch::LinksHostSettle(door) => door.check(),
            Launch::LinksSixGather(door) => door.check(),
            Launch::LinksSixSettleTap(door) => door.check(),
            Launch::LinksHostSettleTap(door) => door.check(),
            Launch::LinksEightSettle(door) => door.check(),
            Launch::LinksEightSettleTap(door) => door.check(),
            Launch::LinksEightGather(door) => door.check(),
            Launch::LinksQwenOut(door) => door.check(),
            Launch::LinksShuttle(door) => door.check(),
            Launch::LinksQwenLongOut(door) => door.check(),
            Launch::LinksQwenLongSend(door) => door.check(),
            Launch::LinksQwenLongGather(door) => door.check(),
            Launch::LinksQwenLongReduce(door) => door.check(),
            Launch::LinksQwenShareHeads(door) => door.check(),
            Launch::LinksQwenOwnHeads(door) => door.check(),
            Launch::LinksQwenShareExperts(door) => door.check(),
            Launch::LinksQwenLongMix(door) => door.check(),
            Launch::LinksQwenFirstMix(door) => door.check(),
            Launch::LinksQwenDelta(door) => door.check(),
            Launch::LinksQwenIndexed(door) => door.check(),
            Launch::LinksQwenPackedOut(door) => door.check(),
            Launch::LinksQwenPick(door) => door.check(),
            Launch::LinksQwenLexicalGather(door) => door.check(),
            Launch::LinksQwenRank(door) => door.check(),
            Launch::LinksQwenProject(door) => door.check(),
            Launch::LinksInkMix(door) => door.check(),
            Launch::LinksInkExit16(door) => door.check(),
            Launch::LinksInkExit32(door) => door.check(),
            Launch::LinksInkExit47(door) => door.check(),
            Launch::LinksTwelve(door) => door.check(),
            Launch::LinksAttendEight(door) => door.check(),
            Launch::MultiplyPlain(door) => door.check(),
            Launch::MultiplySplit(door) => door.check(),
            Launch::MultiplySilu(door) => door.check(),
            Launch::MultiplyTallPlain(door) => door.check(),
            Launch::MultiplyTallSplit(door) => door.check(),
            Launch::MultiplyTallSilu(door) => door.check(),
            Launch::MultiplyLtPlain(door) => door.check(),
            Launch::MultiplyLtSplit(door) => door.check(),
            Launch::MultiplyLtSilu(door) => door.check(),
            Launch::MultiplyTallTaps(door) => door.check(),
            Launch::MultiplyNanoPanel(door) => door.check(),
            Launch::MultiplyHalfRows(door) => door.check(),
            Launch::MultiplyQpn8(door) => door.check(),
            Launch::MultiplyInkOpenLocal(door) => door.check(),
            Launch::MultiplyInkOpenGlobal(door) => door.check(),
            Launch::MultiplyInkOpenOut(door) => door.check(),
            Launch::MultiplyInkWide(door) => door.check(),
            Launch::MultiplyTwelvePlain(door) => door.check(),
            Launch::MultiplyTwelveSplit(door) => door.check(),
            Launch::MultiplyTwelveSilu(door) => door.check(),
            Launch::MultiplyTwelveDeal(door) => door.check(),
            Launch::MultiplyTwelveRows(door) => door.check(),
            Launch::NormFirst(door) => door.check(),
            Launch::NormSandwich(door) => door.check(),
            Launch::NormRms(door) => door.check(),
            Launch::NormFirstHalf(door) => door.check(),
            Launch::RoundWalk(door) => door.check(),
            Launch::RoundQwen(door) => door.check(),
            Launch::RoundQwenCards(door) => door.check(),
            Launch::RoundNano(door) => door.check(),
            Launch::RoundNanoDraft(door) => door.check(),
            Launch::RoundQwenLayers(door) => door.check(),
            Launch::RoundQwenLayersOne(door) => door.check(),
            Launch::RoundQwenLayersTwelveOne(door) => door.check(),
            Launch::StateExpand(door) => door.check(),
            Launch::StateMix(door) => door.check(),
            Launch::StateInject(door) => door.check(),
            Launch::StateLexical(door) => door.check(),
            Launch::StateDelta(door) => door.check(),
            Launch::StateAddMix(door) => door.check(),
            Launch::StateTriple(door) => door.check(),
            Launch::StateReadThree(door) => door.check(),
            Launch::StateWriteThree(door) => door.check(),
            Launch::StateNanoReadLatent(door) => door.check(),
            Launch::StateNanoReadOwn(door) => door.check(),
            Launch::StateNanoBetween(door) => door.check(),
            Launch::StateNanoWords(door) => door.check(),
            Launch::StateNanoFinal(door) => door.check(),
            Launch::StateNanoReadShare(door) => door.check(),
            Launch::StateNanoReadUp(door) => door.check(),
            Launch::StateNanoReadRows(door) => door.check(),
            Launch::StateNanoReadWide(door) => door.check(),
            Launch::StateNanoRead(door) => door.check(),
            Launch::StateGdp(door) => door.check(),
            Launch::StateSeed(door) => door.check(),
            Launch::StateSeedStamp(door) => door.check(),
            Launch::StateSeedStampMany(door) => door.check(),
            Launch::StateEngram(door) => door.check(),
            Launch::StateEngramRows(door) => door.check(),
            Launch::StateEngramGate(door) => door.check(),
            Launch::StateEngramRows8(door) => door.check(),
            Launch::StateEngramGate8(door) => door.check(),
            Launch::StateSinkhorn(door) => door.check(),
            Launch::StateTransport(door) => door.check(),
            Launch::StateTap(door) => door.check(),
            Launch::StateDeltaProject(door) => door.check(),
            Launch::StateDeltaPart(door) => door.check(),
            Launch::StateQwenMix(door) => door.check(),
            Launch::StateQwenMixer(door) => door.check(),
            Launch::StateQwenDelta(door) => door.check(),
            Launch::StateQwenFeatures(door) => door.check(),
            Launch::StateQwenLexed(door) => door.check(),
            Launch::StateQwenSettle(door) => door.check(),
            Launch::StateQwenMixerOne(door) => door.check(),
            Launch::StateQwenMixerTwelveOne(door) => door.check(),
            Launch::StateQwenDeltaOne(door) => door.check(),
            Launch::StateQwenDeltaTwelveOne(door) => door.check(),
            Launch::StateQwenDeltaWideTwelveOne(door) => door.check(),
            Launch::StateQwenOpenTwelve(door) => door.check(),
            Launch::StateQwenSettleOne(door) => door.check(),
            Launch::StateQwenFeaturesOne(door) => door.check(),
            Launch::StateQwenLexedOne(door) => door.check(),
            Launch::StateQwenLexical(door) => door.check(),
            Launch::StateFlashReadRows(door) => door.check(),
            Launch::StateFlashReadGate(door) => door.check(),
            Launch::StateFlashReadFold(door) => door.check(),
            Launch::StateFlashReadUpdate(door) => door.check(),
            Launch::StateFlashReadMix(door) => door.check(),
            Launch::StateFlashReadPost(door) => door.check(),
            Launch::StateFlashReadWrite(door) => door.check(),
            Launch::StateFlashReadTap(door) => door.check(),
            Launch::StateQwenLongDelta(door) => door.check(),
            Launch::StateQwenLongLexical(door) => door.check(),
            Launch::StateM8(door) => door.check(),
            Launch::StateAddM8(door) => door.check(),
            Launch::StateQwenM8(door) => door.check(),
            Launch::StateQwenTurnDelta(door) => door.check(),
            Launch::StateQwenTurnLexical(door) => door.check(),
            Launch::StateQwenBlockDelta(door) => door.check(),
            Launch::StateQwenBlockDeltaOne(door) => door.check(),
            Launch::StateQwenBlockInner(door) => door.check(),
            Launch::StateQwenGather(door) => door.check(),
            Launch::StateQwenNgram(door) => door.check(),
            Launch::StateQwenConvolve(door) => door.check(),
            Launch::VisionPatch(door) => door.check(),
            Launch::VisionDense(door) => door.check(),
            Launch::VisionStart(door) => door.check(),
            Launch::VisionCenter(door) => door.check(),
            Launch::VisionTurn(door) => door.check(),
            Launch::VisionAttend(door) => door.check(),
            Launch::VisionAdd(door) => door.check(),
            Launch::VisionGelu(door) => door.check(),
            Launch::VisionShuffle(door) => door.check(),
            Launch::VisionPut(door) => door.check(),
            Launch::VisionFlashPatch(door) => door.check(),
            Launch::VisionFlashCenter(door) => door.check(),
            Launch::VisionFlashSplit(door) => door.check(),
            Launch::VisionFlashAttend(door) => door.check(),
            Launch::VisionFlashAdd(door) => door.check(),
            Launch::VisionFlashGate(door) => door.check(),
            Launch::VisionFlashCells(door) => door.check(),
            Launch::VisionFlashWiden(door) => door.check(),
            Launch::VisionFlashRows(door) => door.check(),
            Launch::VisionFlashFrame(door) => door.check(),
            Launch::VisionFlashOver(door) => door.check(),
            Launch::VisionQwenPatch(door) => door.check(),
            Launch::VisionQwenCenter(door) => door.check(),
            Launch::VisionQwenDense(door) => door.check(),
            Launch::VisionQwenTurn(door) => door.check(),
            Launch::VisionQwenAttend(door) => door.check(),
            Launch::VisionQwenAdd(door) => door.check(),
            Launch::VisionQwenOver(door) => door.check(),
        }
    }
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        match self {
            Launch::AttentionRoundWindow(door) => door.touches(),
            Launch::AttentionRoundAll(door) => door.touches(),
            Launch::AttentionRoundsWindow(door) => door.touches(),
            Launch::AttentionRoundsAll(door) => door.touches(),
            Launch::AttentionKeepWindow(door) => door.touches(),
            Launch::AttentionKeepAll(door) => door.touches(),
            Launch::AttentionPromptWindow(door) => door.touches(),
            Launch::AttentionPromptAll(door) => door.touches(),
            Launch::AttentionIndexed(door) => door.touches(),
            Launch::AttentionIndexKeys(door) => door.touches(),
            Launch::AttentionNanoRead(door) => door.touches(),
            Launch::AttentionNanoReadRaw(door) => door.touches(),
            Launch::AttentionNanoReadTp(door) => door.touches(),
            Launch::AttentionNanoReadRank(door) => door.touches(),
            Launch::AttentionNanoReadLong(door) => door.touches(),
            Launch::AttentionNanoPass(door) => door.touches(),
            Launch::AttentionNanoPassAsks(door) => door.touches(),
            Launch::AttentionSparseMqa(door) => door.touches(),
            Launch::AttentionLatentAsk(door) => door.touches(),
            Launch::AttentionLatentRoundAsk(door) => door.touches(),
            Launch::AttentionLatentPromptAsk(door) => door.touches(),
            Launch::AttentionLatentSplit(door) => door.touches(),
            Launch::AttentionLatentQuery(door) => door.touches(),
            Launch::AttentionLatentQueries(door) => door.touches(),
            Launch::AttentionLatentGroups(door) => door.touches(),
            Launch::AttentionLatentBack(door) => door.touches(),
            Launch::AttentionLatentEngram(door) => door.touches(),
            Launch::AttentionEightSplit(door) => door.touches(),
            Launch::AttentionEightSolo(door) => door.touches(),
            Launch::AttentionEightQuery(door) => door.touches(),
            Launch::AttentionEightGroups(door) => door.touches(),
            Launch::AttentionEightBack(door) => door.touches(),
            Launch::AttentionEightEngram(door) => door.touches(),
            Launch::AttentionLatentPair(door) => door.touches(),
            Launch::AttentionLatentSingle(door) => door.touches(),
            Launch::AttentionLatentPromptPair(door) => door.touches(),
            Launch::AttentionLatentPromptSingle(door) => door.touches(),
            Launch::AttentionLatentStore(door) => door.touches(),
            Launch::AttentionLatentNear(door) => door.touches(),
            Launch::AttentionLatentRead(door) => door.touches(),
            Launch::AttentionLatentSeek(door) => door.touches(),
            Launch::AttentionLatentOwn(door) => door.touches(),
            Launch::AttentionLatentSend(door) => door.touches(),
            Launch::AttentionLatentContend(door) => door.touches(),
            Launch::AttentionLatentBest(door) => door.touches(),
            Launch::AttentionLatentBestRemap(door) => door.touches(),
            Launch::AttentionLatentWide(door) => door.touches(),
            Launch::AttentionLatentNorm128(door) => door.touches(),
            Launch::AttentionLatentNorm512(door) => door.touches(),
            Launch::AttentionLatentNorm1280(door) => door.touches(),
            Launch::AttentionLatentWindow(door) => door.touches(),
            Launch::AttentionLatentFew(door) => door.touches(),
            Launch::AttentionLatentScores(door) => door.touches(),
            Launch::AttentionLatentValues(door) => door.touches(),
            Launch::AttentionLatentPublish(door) => door.touches(),
            Launch::AttentionLatentClear(door) => door.touches(),
            Launch::AttentionLatentHigh(door) => door.touches(),
            Launch::AttentionLatentLow(door) => door.touches(),
            Launch::AttentionLatentCounts(door) => door.touches(),
            Launch::AttentionLatentPick(door) => door.touches(),
            Launch::AttentionLatentPack(door) => door.touches(),
            Launch::AttentionLatentPlace(door) => door.touches(),
            Launch::AttentionLatentPush(door) => door.touches(),
            Launch::AttentionLatentTake(door) => door.touches(),
            Launch::AttentionLatentLong(door) => door.touches(),
            Launch::AttentionLatentCut(door) => door.touches(),
            Launch::AttentionLatentBlocks(door) => door.touches(),
            Launch::AttentionLatentRefine(door) => door.touches(),
            Launch::AttentionLatentFp8(door) => door.touches(),
            Launch::AttentionLatentWindow32(door) => door.touches(),
            Launch::AttentionLatentValues32(door) => door.touches(),
            Launch::AttentionLatent(door) => door.touches(),
            Launch::AttentionCompress(door) => door.touches(),
            Launch::AttentionSelect(door) => door.touches(),
            Launch::AttentionAttend(door) => door.touches(),
            Launch::AttentionLatentFrame(door) => door.touches(),
            Launch::AttentionLatentScan(door) => door.touches(),
            Launch::AttentionLatentSum(door) => door.touches(),
            Launch::AttentionLatentPost(door) => door.touches(),
            Launch::AttentionLatentRemap(door) => door.touches(),
            Launch::AttentionLatentMixed(door) => door.touches(),
            Launch::AttentionEightMixed(door) => door.touches(),
            Launch::AttentionEightNear(door) => door.touches(),
            Launch::AttentionLatentAttend(door) => door.touches(),
            Launch::AttentionLatentRaw(door) => door.touches(),
            Launch::AttentionLatentClock(door) => door.touches(),
            Launch::AttentionEightClock(door) => door.touches(),
            Launch::AttentionLatentFinish(door) => door.touches(),
            Launch::AttentionLatentSolo(door) => door.touches(),
            Launch::AttentionLatentReset(door) => door.touches(),
            Launch::AttentionLatentAppend(door) => door.touches(),
            Launch::AttentionLatentSeekMixed(door) => door.touches(),
            Launch::AttentionLatentIndexClock(door) => door.touches(),
            Launch::AttentionEightIndexAsk(door) => door.touches(),
            Launch::AttentionLatentShare(door) => door.touches(),
            Launch::AttentionLatentShort(door) => door.touches(),
            Launch::AttentionEightSeekMixed(door) => door.touches(),
            Launch::AttentionEightOwn(door) => door.touches(),
            Launch::AttentionEightShare(door) => door.touches(),
            Launch::AttentionEightSend(door) => door.touches(),
            Launch::AttentionEightContend(door) => door.touches(),
            Launch::AttentionEightBest(door) => door.touches(),
            Launch::AttentionEightWide(door) => door.touches(),
            Launch::AttentionEightShort(door) => door.touches(),
            Launch::AttentionLatentClockBoth(door) => door.touches(),
            Launch::AttentionLatentCompressPair(door) => door.touches(),
            Launch::AttentionLatentCompressSingle(door) => door.touches(),
            Launch::AttentionEightCompressPair(door) => door.touches(),
            Launch::AttentionEightCompressSingle(door) => door.touches(),
            Launch::AttentionLatentPrompt8(door) => door.touches(),
            Launch::AttentionLatentPrompt5(door) => door.touches(),
            Launch::AttentionIndexedProject(door) => door.touches(),
            Launch::AttentionIndexedPart(door) => door.touches(),
            Launch::AttentionQwenHeads(door) => door.touches(),
            Launch::AttentionQwenHeadsOne(door) => door.touches(),
            Launch::AttentionQwenHeadsTwelveOne(door) => door.touches(),
            Launch::AttentionQwenHeadsWideOne(door) => door.touches(),
            Launch::AttentionQwenHeadsWideTwelveOne(door) => door.touches(),
            Launch::AttentionLatentPromptSplit(door) => door.touches(),
            Launch::AttentionLatentPromptRead(door) => door.touches(),
            Launch::AttentionLatentPromptHot(door) => door.touches(),
            Launch::AttentionLatentPromptKeys(door) => door.touches(),
            Launch::AttentionLatentPromptPlace(door) => door.touches(),
            Launch::AttentionLatentPromptSpread(door) => door.touches(),
            Launch::AttentionLatentPromptScatter(door) => door.touches(),
            Launch::AttentionLatentPromptMeet(door) => door.touches(),
            Launch::AttentionLatentPromptProduct(door) => door.touches(),
            Launch::AttentionLatentPromptOutput(door) => door.touches(),
            Launch::AttentionLatentPromptDown(door) => door.touches(),
            Launch::AttentionLatentPromptExpand(door) => door.touches(),
            Launch::AttentionLatentPromptPush(door) => door.touches(),
            Launch::AttentionLatentPromptTake(door) => door.touches(),
            Launch::AttentionLatentPromptQueries(door) => door.touches(),
            Launch::AttentionLatentPromptWeights(door) => door.touches(),
            Launch::AttentionLatentPromptClock(door) => door.touches(),
            Launch::AttentionQwenLongIndex(door) => door.touches(),
            Launch::AttentionQwenLongInner(door) => door.touches(),
            Launch::AttentionQwenLongIndexOne(door) => door.touches(),
            Launch::AttentionInkTable(door) => door.touches(),
            Launch::AttentionInkLocal(door) => door.touches(),
            Launch::AttentionInkGlobal(door) => door.touches(),
            Launch::AttentionRoundEight(door) => door.touches(),
            Launch::AttentionRoundsEight(door) => door.touches(),
            Launch::AttentionKeepEight(door) => door.touches(),
            Launch::AttentionPromptEight(door) => door.touches(),
            Launch::DraftTap(door) => door.touches(),
            Launch::DraftFollow(door) => door.touches(),
            Launch::DraftShift(door) => door.touches(),
            Launch::DraftFeatures(door) => door.touches(),
            Launch::DraftRemember(door) => door.touches(),
            Launch::DraftBegin(door) => door.touches(),
            Launch::DraftShiftEight(door) => door.touches(),
            Launch::DraftProject(door) => door.touches(),
            Launch::DraftFilter(door) => door.touches(),
            Launch::DraftJoin(door) => door.touches(),
            Launch::DraftProduct(door) => door.touches(),
            Launch::DraftTurn(door) => door.touches(),
            Launch::DraftLook(door) => door.touches(),
            Launch::DraftCollect(door) => door.touches(),
            Launch::DraftMasks(door) => door.touches(),
            Launch::DraftLists(door) => door.touches(),
            Launch::DraftRank(door) => door.touches(),
            Launch::DraftEdges(door) => door.touches(),
            Launch::DraftPropose(door) => door.touches(),
            Launch::DraftSizedTap(door) => door.touches(),
            Launch::DraftSizedTapTen(door) => door.touches(),
            Launch::DraftHalfFeatures(door) => door.touches(),
            Launch::DraftHalfFeaturesTen(door) => door.touches(),
            Launch::DraftSizedFilter(door) => door.touches(),
            Launch::DraftSizedTurn(door) => door.touches(),
            Launch::DraftSizedLists(door) => door.touches(),
            Launch::DraftSizedRank(door) => door.touches(),
            Launch::DraftSizedEdges(door) => door.touches(),
            Launch::DraftPair(door) => door.touches(),
            Launch::DraftPrior(door) => door.touches(),
            Launch::DraftBranch(door) => door.touches(),
            Launch::DraftResidual(door) => door.touches(),
            Launch::DraftSparkVerify(door) => door.touches(),
            Launch::DraftSparkVerifyFour(door) => door.touches(),
            Launch::DraftSparkAttend(door) => door.touches(),
            Launch::DraftSparkAttendMany(door) => door.touches(),
            Launch::DraftSparkContext(door) => door.touches(),
            Launch::DraftSparkContextMany(door) => door.touches(),
            Launch::DraftSparkHead(door) => door.touches(),
            Launch::DraftSparkChain(door) => door.touches(),
            Launch::DraftSparkChainFour(door) => door.touches(),
            Launch::DraftSparkChainFourMany(door) => door.touches(),
            Launch::DraftSparkDraw(door) => door.touches(),
            Launch::DraftSparkWeigh(door) => door.touches(),
            Launch::DraftSparkLast(door) => door.touches(),
            Launch::DraftSparkDrawFour(door) => door.touches(),
            Launch::DraftSparkWeighFour(door) => door.touches(),
            Launch::DraftSparkLastFour(door) => door.touches(),
            Launch::DraftSparkOpen(door) => door.touches(),
            Launch::DraftSparkOpenMany(door) => door.touches(),
            Launch::DraftSparkUp(door) => door.touches(),
            Launch::DraftSparkUpMany(door) => door.touches(),
            Launch::DraftSparkDown(door) => door.touches(),
            Launch::DraftSparkDownMany(door) => door.touches(),
            Launch::DraftSparkSettle(door) => door.touches(),
            Launch::DraftSparkSettleMany(door) => door.touches(),
            Launch::DraftVerify(door) => door.touches(),
            Launch::DraftContext(door) => door.touches(),
            Launch::DraftMarkov(door) => door.touches(),
            Launch::DraftQwenHead(door) => door.touches(),
            Launch::DraftQwenHistory(door) => door.touches(),
            Launch::DraftDenseSeed(door) => door.touches(),
            Launch::DraftDenseJoin(door) => door.touches(),
            Launch::DraftDenseKeep(door) => door.touches(),
            Launch::DraftDenseKeepFour(door) => door.touches(),
            Launch::DraftCausal(door) => door.touches(),
            Launch::DraftQwenPast(door) => door.touches(),
            Launch::DraftQwenPastOne(door) => door.touches(),
            Launch::DraftQwenPastTen(door) => door.touches(),
            Launch::DraftQwenPastTenOne(door) => door.touches(),
            Launch::DraftQwenBlock(door) => door.touches(),
            Launch::DraftQwenBlockOne(door) => door.touches(),
            Launch::DraftQwenBlockFour(door) => door.touches(),
            Launch::DraftQwenBlockFourOne(door) => door.touches(),
            Launch::DraftQwenRings(door) => door.touches(),
            Launch::DraftChain(door) => door.touches(),
            Launch::DraftSparkStamp(door) => door.touches(),
            Launch::DraftSparkConfirm(door) => door.touches(),
            Launch::DraftSparkConfirmWide(door) => door.touches(),
            Launch::DraftSparkFlat(door) => door.touches(),
            Launch::DraftSparkNote(door) => door.touches(),
            Launch::DraftSparkLogits(door) => door.touches(),
            Launch::DraftSparkPanel(door) => door.touches(),
            Launch::DraftSparkScan(door) => door.touches(),
            Launch::DraftSparkSift(door) => door.touches(),
            Launch::DraftSparkFlatHead(door) => door.touches(),
            Launch::DraftSparkFlatHeadMulti(door) => door.touches(),
            Launch::DraftSparkScanMany(door) => door.touches(),
            Launch::DraftSparkChainHeadMulti(door) => door.touches(),
            Launch::DraftSparkSiftConfirm(door) => door.touches(),
            Launch::DraftSparkSiftConfirmMany(door) => door.touches(),
            Launch::DraftNanoKeys(door) => door.touches(),
            Launch::DraftNanoSearch(door) => door.touches(),
            Launch::DraftQwenScreen(door) => door.touches(),
            Launch::DraftQwenJoin(door) => door.touches(),
            Launch::DraftQwenPick(door) => door.touches(),
            Launch::DraftQwenPickOne(door) => door.touches(),
            Launch::DraftBeginHalf(door) => door.touches(),
            Launch::DrawTiles(door) => door.touches(),
            Launch::DrawChoose(door) => door.touches(),
            Launch::DrawPick(door) => door.touches(),
            Launch::DrawAdjust(door) => door.touches(),
            Launch::DrawMask(door) => door.touches(),
            Launch::DrawLogprobs(door) => door.touches(),
            Launch::ExpertsRoute(door) => door.touches(),
            Launch::ExpertsSkinny(door) => door.touches(),
            Launch::ExpertsShared(door) => door.touches(),
            Launch::ExpertsDirect(door) => door.touches(),
            Launch::ExpertsSquared(door) => door.touches(),
            Launch::ExpertsNanoReadJoin(door) => door.touches(),
            Launch::ExpertsNanoReadTail(door) => door.touches(),
            Launch::ExpertsNanoReadDown(door) => door.touches(),
            Launch::ExpertsNanoReadLinear(door) => door.touches(),
            Launch::ExpertsNanoReadRouter(door) => door.touches(),
            Launch::ExpertsChooseTen(door) => door.touches(),
            Launch::ExpertsLatent(door) => door.touches(),
            Launch::ExpertsNanoReadBeside(door) => door.touches(),
            Launch::ExpertsNanoPassMix(door) => door.touches(),
            Launch::ExpertsNanoRead(door) => door.touches(),
            Launch::ExpertsRankSlots(door) => door.touches(),
            Launch::ExpertsBank(door) => door.touches(),
            Launch::ExpertsSixMoe(door) => door.touches(),
            Launch::ExpertsSixBalance(door) => door.touches(),
            Launch::ExpertsEightMoe(door) => door.touches(),
            Launch::ExpertsEightBalance(door) => door.touches(),
            Launch::ExpertsFlashRead(door) => door.touches(),
            Launch::ExpertsFlashThird(door) => door.touches(),
            Launch::ExpertsFlashAct(door) => door.touches(),
            Launch::ExpertsFlashJoin(door) => door.touches(),
            Launch::ExpertsFlashJoinPost(door) => door.touches(),
            Launch::ExpertsQwenRoute(door) => door.touches(),
            Launch::ExpertsQwenSend(door) => door.touches(),
            Launch::ExpertsQwenMoe(door) => door.touches(),
            Launch::ExpertsQwenMoeOne(door) => door.touches(),
            Launch::ExpertsQwenMoeTwelveOne(door) => door.touches(),
            Launch::ExpertsQwenWideOne(door) => door.touches(),
            Launch::ExpertsQwenWideTwelveOne(door) => door.touches(),
            Launch::ExpertsQwenPostOne(door) => door.touches(),
            Launch::ExpertsFlashLogits(door) => door.touches(),
            Launch::ExpertsFlashChoose(door) => door.touches(),
            Launch::ExpertsQwenLongRoute(door) => door.touches(),
            Launch::ExpertsQwenRows(door) => door.touches(),
            Launch::ExpertsQwenRowsOne(door) => door.touches(),
            Launch::ExpertsQwenSharedOne(door) => door.touches(),
            Launch::ExpertsQwenShortGate(door) => door.touches(),
            Launch::ExpertsPlacedSix(door) => door.touches(),
            Launch::ExpertsPlacedRead(door) => door.touches(),
            Launch::ExpertsKeep(door) => door.touches(),
            Launch::ExpertsKeepSix(door) => door.touches(),
            Launch::ExpertsForget(door) => door.touches(),
            Launch::ExpertsTimeRead(door) => door.touches(),
            Launch::ExpertsSplitRead(door) => door.touches(),
            Launch::ExpertsPrefetchRead(door) => door.touches(),
            Launch::ExpertsSplitSweep(door) => door.touches(),
            Launch::ExpertsSweepSend(door) => door.touches(),
            Launch::ExpertsSweepSum(door) => door.touches(),
            Launch::ExpertsBankChoose(door) => door.touches(),
            Launch::ExpertsRefill(door) => door.touches(),
            Launch::ExpertsBankBring(door) => door.touches(),
            Launch::ExpertsBankRest(door) => door.touches(),
            Launch::ExpertsBankGate(door) => door.touches(),
            Launch::ExpertsBankDown(door) => door.touches(),
            Launch::ExpertsBankKeep(door) => door.touches(),
            Launch::ExpertsSweepPost(door) => door.touches(),
            Launch::ExpertsHostSix(door) => door.touches(),
            Launch::ExpertsHostPost(door) => door.touches(),
            Launch::ExpertsHostSum(door) => door.touches(),
            Launch::ExpertsExl3Read(door) => door.touches(),
            Launch::ExpertsMixedRead(door) => door.touches(),
            Launch::ExpertsCrewSix(door) => door.touches(),
            Launch::ExpertsCrewEight(door) => door.touches(),
            Launch::HeadCapped(door) => door.touches(),
            Launch::HeadGreedyHalf(door) => door.touches(),
            Launch::HeadShortlist(door) => door.touches(),
            Launch::HeadGuess(door) => door.touches(),
            Launch::HeadWinner(door) => door.touches(),
            Launch::HeadScan(door) => door.touches(),
            Launch::HeadNanoSift(door) => door.touches(),
            Launch::HeadQwenSift(door) => door.touches(),
            Launch::HeadQwenSiftOne(door) => door.touches(),
            Launch::HeadQwenSiftWideOne(door) => door.touches(),
            Launch::LinksAttend(door) => door.touches(),
            Launch::LinksSum(door) => door.touches(),
            Launch::LinksSumRows(door) => door.touches(),
            Launch::LinksSumPosted(door) => door.touches(),
            Launch::LinksSandwich(door) => door.touches(),
            Launch::LinksFinish(door) => door.touches(),
            Launch::LinksKeep(door) => door.touches(),
            Launch::LinksInlet(door) => door.touches(),
            Launch::LinksOutlet(door) => door.touches(),
            Launch::LinksBest(door) => door.touches(),
            Launch::LinksTiles(door) => door.touches(),
            Launch::LinksScores(door) => door.touches(),
            Launch::LinksTable(door) => door.touches(),
            Launch::LinksShift(door) => door.touches(),
            Launch::LinksRemember(door) => door.touches(),
            Launch::LinksLook(door) => door.touches(),
            Launch::LinksRank(door) => door.touches(),
            Launch::LinksPropose(door) => door.touches(),
            Launch::LinksStage(door) => door.touches(),
            Launch::LinksReceipt(door) => door.touches(),
            Launch::LinksStageEight(door) => door.touches(),
            Launch::LinksReceiptMulti(door) => door.touches(),
            Launch::LinksDeal(door) => door.touches(),
            Launch::LinksOwn(door) => door.touches(),
            Launch::LinksSpread(door) => door.touches(),
            Launch::LinksTap(door) => door.touches(),
            Launch::LinksFeatures(door) => door.touches(),
            Launch::LinksQwenSum(door) => door.touches(),
            Launch::LinksQwenBest(door) => door.touches(),
            Launch::LinksQwenScores(door) => door.touches(),
            Launch::LinksNanoWide(door) => door.touches(),
            Launch::LinksNanoLatent(door) => door.touches(),
            Launch::LinksCarry(door) => door.touches(),
            Launch::LinksSixSettle(door) => door.touches(),
            Launch::LinksHostSettle(door) => door.touches(),
            Launch::LinksSixGather(door) => door.touches(),
            Launch::LinksSixSettleTap(door) => door.touches(),
            Launch::LinksHostSettleTap(door) => door.touches(),
            Launch::LinksEightSettle(door) => door.touches(),
            Launch::LinksEightSettleTap(door) => door.touches(),
            Launch::LinksEightGather(door) => door.touches(),
            Launch::LinksQwenOut(door) => door.touches(),
            Launch::LinksShuttle(door) => door.touches(),
            Launch::LinksQwenLongOut(door) => door.touches(),
            Launch::LinksQwenLongSend(door) => door.touches(),
            Launch::LinksQwenLongGather(door) => door.touches(),
            Launch::LinksQwenLongReduce(door) => door.touches(),
            Launch::LinksQwenShareHeads(door) => door.touches(),
            Launch::LinksQwenOwnHeads(door) => door.touches(),
            Launch::LinksQwenShareExperts(door) => door.touches(),
            Launch::LinksQwenLongMix(door) => door.touches(),
            Launch::LinksQwenFirstMix(door) => door.touches(),
            Launch::LinksQwenDelta(door) => door.touches(),
            Launch::LinksQwenIndexed(door) => door.touches(),
            Launch::LinksQwenPackedOut(door) => door.touches(),
            Launch::LinksQwenPick(door) => door.touches(),
            Launch::LinksQwenLexicalGather(door) => door.touches(),
            Launch::LinksQwenRank(door) => door.touches(),
            Launch::LinksQwenProject(door) => door.touches(),
            Launch::LinksInkMix(door) => door.touches(),
            Launch::LinksInkExit16(door) => door.touches(),
            Launch::LinksInkExit32(door) => door.touches(),
            Launch::LinksInkExit47(door) => door.touches(),
            Launch::LinksTwelve(door) => door.touches(),
            Launch::LinksAttendEight(door) => door.touches(),
            Launch::MultiplyPlain(door) => door.touches(),
            Launch::MultiplySplit(door) => door.touches(),
            Launch::MultiplySilu(door) => door.touches(),
            Launch::MultiplyTallPlain(door) => door.touches(),
            Launch::MultiplyTallSplit(door) => door.touches(),
            Launch::MultiplyTallSilu(door) => door.touches(),
            Launch::MultiplyLtPlain(door) => door.touches(),
            Launch::MultiplyLtSplit(door) => door.touches(),
            Launch::MultiplyLtSilu(door) => door.touches(),
            Launch::MultiplyTallTaps(door) => door.touches(),
            Launch::MultiplyNanoPanel(door) => door.touches(),
            Launch::MultiplyHalfRows(door) => door.touches(),
            Launch::MultiplyQpn8(door) => door.touches(),
            Launch::MultiplyInkOpenLocal(door) => door.touches(),
            Launch::MultiplyInkOpenGlobal(door) => door.touches(),
            Launch::MultiplyInkOpenOut(door) => door.touches(),
            Launch::MultiplyInkWide(door) => door.touches(),
            Launch::MultiplyTwelvePlain(door) => door.touches(),
            Launch::MultiplyTwelveSplit(door) => door.touches(),
            Launch::MultiplyTwelveSilu(door) => door.touches(),
            Launch::MultiplyTwelveDeal(door) => door.touches(),
            Launch::MultiplyTwelveRows(door) => door.touches(),
            Launch::NormFirst(door) => door.touches(),
            Launch::NormSandwich(door) => door.touches(),
            Launch::NormRms(door) => door.touches(),
            Launch::NormFirstHalf(door) => door.touches(),
            Launch::RoundWalk(door) => door.touches(),
            Launch::RoundQwen(door) => door.touches(),
            Launch::RoundQwenCards(door) => door.touches(),
            Launch::RoundNano(door) => door.touches(),
            Launch::RoundNanoDraft(door) => door.touches(),
            Launch::RoundQwenLayers(door) => door.touches(),
            Launch::RoundQwenLayersOne(door) => door.touches(),
            Launch::RoundQwenLayersTwelveOne(door) => door.touches(),
            Launch::StateExpand(door) => door.touches(),
            Launch::StateMix(door) => door.touches(),
            Launch::StateInject(door) => door.touches(),
            Launch::StateLexical(door) => door.touches(),
            Launch::StateDelta(door) => door.touches(),
            Launch::StateAddMix(door) => door.touches(),
            Launch::StateTriple(door) => door.touches(),
            Launch::StateReadThree(door) => door.touches(),
            Launch::StateWriteThree(door) => door.touches(),
            Launch::StateNanoReadLatent(door) => door.touches(),
            Launch::StateNanoReadOwn(door) => door.touches(),
            Launch::StateNanoBetween(door) => door.touches(),
            Launch::StateNanoWords(door) => door.touches(),
            Launch::StateNanoFinal(door) => door.touches(),
            Launch::StateNanoReadShare(door) => door.touches(),
            Launch::StateNanoReadUp(door) => door.touches(),
            Launch::StateNanoReadRows(door) => door.touches(),
            Launch::StateNanoReadWide(door) => door.touches(),
            Launch::StateNanoRead(door) => door.touches(),
            Launch::StateGdp(door) => door.touches(),
            Launch::StateSeed(door) => door.touches(),
            Launch::StateSeedStamp(door) => door.touches(),
            Launch::StateSeedStampMany(door) => door.touches(),
            Launch::StateEngram(door) => door.touches(),
            Launch::StateEngramRows(door) => door.touches(),
            Launch::StateEngramGate(door) => door.touches(),
            Launch::StateEngramRows8(door) => door.touches(),
            Launch::StateEngramGate8(door) => door.touches(),
            Launch::StateSinkhorn(door) => door.touches(),
            Launch::StateTransport(door) => door.touches(),
            Launch::StateTap(door) => door.touches(),
            Launch::StateDeltaProject(door) => door.touches(),
            Launch::StateDeltaPart(door) => door.touches(),
            Launch::StateQwenMix(door) => door.touches(),
            Launch::StateQwenMixer(door) => door.touches(),
            Launch::StateQwenDelta(door) => door.touches(),
            Launch::StateQwenFeatures(door) => door.touches(),
            Launch::StateQwenLexed(door) => door.touches(),
            Launch::StateQwenSettle(door) => door.touches(),
            Launch::StateQwenMixerOne(door) => door.touches(),
            Launch::StateQwenMixerTwelveOne(door) => door.touches(),
            Launch::StateQwenDeltaOne(door) => door.touches(),
            Launch::StateQwenDeltaTwelveOne(door) => door.touches(),
            Launch::StateQwenDeltaWideTwelveOne(door) => door.touches(),
            Launch::StateQwenOpenTwelve(door) => door.touches(),
            Launch::StateQwenSettleOne(door) => door.touches(),
            Launch::StateQwenFeaturesOne(door) => door.touches(),
            Launch::StateQwenLexedOne(door) => door.touches(),
            Launch::StateQwenLexical(door) => door.touches(),
            Launch::StateFlashReadRows(door) => door.touches(),
            Launch::StateFlashReadGate(door) => door.touches(),
            Launch::StateFlashReadFold(door) => door.touches(),
            Launch::StateFlashReadUpdate(door) => door.touches(),
            Launch::StateFlashReadMix(door) => door.touches(),
            Launch::StateFlashReadPost(door) => door.touches(),
            Launch::StateFlashReadWrite(door) => door.touches(),
            Launch::StateFlashReadTap(door) => door.touches(),
            Launch::StateQwenLongDelta(door) => door.touches(),
            Launch::StateQwenLongLexical(door) => door.touches(),
            Launch::StateM8(door) => door.touches(),
            Launch::StateAddM8(door) => door.touches(),
            Launch::StateQwenM8(door) => door.touches(),
            Launch::StateQwenTurnDelta(door) => door.touches(),
            Launch::StateQwenTurnLexical(door) => door.touches(),
            Launch::StateQwenBlockDelta(door) => door.touches(),
            Launch::StateQwenBlockDeltaOne(door) => door.touches(),
            Launch::StateQwenBlockInner(door) => door.touches(),
            Launch::StateQwenGather(door) => door.touches(),
            Launch::StateQwenNgram(door) => door.touches(),
            Launch::StateQwenConvolve(door) => door.touches(),
            Launch::VisionPatch(door) => door.touches(),
            Launch::VisionDense(door) => door.touches(),
            Launch::VisionStart(door) => door.touches(),
            Launch::VisionCenter(door) => door.touches(),
            Launch::VisionTurn(door) => door.touches(),
            Launch::VisionAttend(door) => door.touches(),
            Launch::VisionAdd(door) => door.touches(),
            Launch::VisionGelu(door) => door.touches(),
            Launch::VisionShuffle(door) => door.touches(),
            Launch::VisionPut(door) => door.touches(),
            Launch::VisionFlashPatch(door) => door.touches(),
            Launch::VisionFlashCenter(door) => door.touches(),
            Launch::VisionFlashSplit(door) => door.touches(),
            Launch::VisionFlashAttend(door) => door.touches(),
            Launch::VisionFlashAdd(door) => door.touches(),
            Launch::VisionFlashGate(door) => door.touches(),
            Launch::VisionFlashCells(door) => door.touches(),
            Launch::VisionFlashWiden(door) => door.touches(),
            Launch::VisionFlashRows(door) => door.touches(),
            Launch::VisionFlashFrame(door) => door.touches(),
            Launch::VisionFlashOver(door) => door.touches(),
            Launch::VisionQwenPatch(door) => door.touches(),
            Launch::VisionQwenCenter(door) => door.touches(),
            Launch::VisionQwenDense(door) => door.touches(),
            Launch::VisionQwenTurn(door) => door.touches(),
            Launch::VisionQwenAttend(door) => door.touches(),
            Launch::VisionQwenAdd(door) => door.touches(),
            Launch::VisionQwenOver(door) => door.touches(),
        }
    }
}
