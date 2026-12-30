// SPDX-License-Identifier: Apache-2.0
//! The same engine with this computer's processor in place of the card: for tests, and for whoever has no V100. Every word is right, and a word takes a second.

use crate::options::Options;
use crate::start::Started;
use model::{Family, Part};
use pack::Pack;
use std::sync::Arc;
use std::sync::mpsc::channel;
use std::thread::Builder;
use talk::Facts;
use watch::Watch;

pub fn start<F: Family>(family: F, packs: Vec<Pack>, options: &Options, phrases: desk::Phrases) -> Result<Started, String> {
    let [pack] = <[Pack; 1]>::try_from(packs).map_err(|packs| format!("a pack for {} cards; paper stands in for a single one", packs.len()))?;
    let mut fit = family.fit(options.without_a_card(), &options.wishes)?;
    let mut part = fit.parts.pop().expect("a model has a card");
    part.bind(&options.pack)?;
    part.settle()?;
    let facts = Facts { name: options.name.clone(), longest: fit.settings.longest, words: fit.words };
    let watch = Watch::without_end(1.try_into().expect("not zero"), engine::UNDER_WAY.try_into().expect("not zero"));
    let (errands, taken) = channel();
    let (running, teller, work) = engine::open(facts, F::policy(fit.batching), fit.settings, vec![errands], watch);
    let serving = move || {
        if let Err(why) = paper::work(part, &pack, &taken, |piece, said| teller.done(piece, said)) {
            eprintln!("honeypot: {why}");
            std::process::exit(1);
        }
    };
    let card = Builder::new().name("card 0".into()).spawn(serving).map_err(|why| why.to_string())?;
    let work = work.with_phrases(phrases);
    let desk = Builder::new().name("desk".into()).spawn(move || work.run()).map_err(|why| why.to_string())?;
    Ok(Started { engine: Arc::new(engine::Teams::new(vec![running])), threads: vec![card, desk] })
}
