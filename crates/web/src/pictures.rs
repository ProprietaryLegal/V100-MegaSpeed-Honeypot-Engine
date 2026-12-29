// SPDX-License-Identifier: Apache-2.0
//! Expand the form's placeholders while the connection still owns the input.
use crate::{Model, Problem, Result};
use talk::Word;
use talk::pictures::{Id, Named, PATCH, Picture};
use text::{Content, Conversation, Message, Part};

pub(crate) struct Support {
    pub hash: fn(&[u8]) -> [u8; 32],
    pub generate: bool,
}

fn parts(message: &Message) -> &[Part] {
    match message {
        Message::User { parts }
        | Message::Tool { parts, .. }
        | Message::NamedTool { parts, .. }
        | Message::Instruction { parts, .. }
        | Message::TimedUser { parts, .. }
        | Message::Addressed { content: Content::Parts(parts), .. } => parts,
        _ => &[],
    }
}

pub(crate) fn prompt(model: &Model, chat: &Conversation, generate: bool) -> Result<(Vec<Word>, Vec<Named>)> {
    let prompt = model.form.prompt(chat)?;
    let mut files = chat
        .messages
        .iter()
        .flat_map(parts)
        .filter_map(|part| match part {
            Part::Picture(data) => Some(data),
            _ => None,
        })
        .peekable();
    if files.peek().is_none() {
        return Ok((prompt, vec![]));
    }
    // a form that knows no pictures would leave them out in silence
    let support = model.pictures.as_ref().filter(|_| model.form.muse());
    let support = support.ok_or_else(|| Problem::bad("image_url and image blocks need a model with picture weights, a pack made with --pictures"))?;
    if generate && !support.generate {
        return Err(Problem::bad("picture answers require a card"));
    }
    let limits = images::Limits { max_bytes: 32 << 20, max_pixels: 1 << 26, max_side: 16384 };
    let mut length = prompt.len();
    let longest = model.engine.facts().longest.0 as usize;
    let mut words = Vec::with_capacity(length);
    let mut pictures: Vec<Named> = vec![];
    let mismatch = || Problem::bad("the picture markers do not match the supplied files");
    for word in prompt {
        if word != PATCH {
            words.push(word);
            continue;
        }
        let file = files.next().ok_or_else(mismatch)?;
        let rgb = images::decode(file, limits).map_err(|e| Problem::bad(e.0))?;
        let input = images::muse::prepare(&rgb).map_err(|e| Problem::bad(e.0))?;
        length += input.words.len() - 1;
        if length > longest {
            return Err(Problem::bad(format!("too many picture and text tokens for the {longest} token context")));
        }
        if !generate {
            words.extend(input.words.into_iter().map(Word));
            continue;
        }

        let mut bytes = format!("muse-glimmer-1.5\0{} {}\0", input.rows, input.columns).into_bytes();
        bytes.reserve(input.patches.len() * 1176 * 4);
        for x in input.patches.as_flattened() {
            bytes.extend(x.to_le_bytes());
        }
        let id = Id((support.hash)(&bytes));
        let named = if let Some(p) = pictures.iter().find(|p| p.picture.id() == id) {
            p
        } else {
            let picture = Picture::new(id, input.rows as usize, input.columns as usize, &input.patches).map_err(Problem::bad)?;
            pictures.push(Named::new(picture).map_err(Problem::bad)?);
            pictures.last().unwrap()
        };
        words.push(Word(200080));
        words.extend(named.words());
        words.push(Word(200081));
    }
    if files.next().is_some() {
        return Err(mismatch());
    }
    Ok((words, pictures))
}
