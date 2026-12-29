// SPDX-License-Identifier: Apache-2.0
//! Flat API functions and Muse's additional deferred definitions share one schema.

use super::{Conversation, Unreadable, bad};
use crate::{Choice, Tool};
use json::At;

#[derive(Clone, Debug)]
pub(crate) struct Function {
    pub tool: Tool,
    pub defer: Option<bool>,
}

pub(crate) enum Offer {
    Loose(Function),
    Namespace {
        name: String,
        description: String,
        deferred: bool,
        members: Vec<Function>,
    },
}

fn flag(at: &At<'_>) -> Result<Option<bool>, Unreadable> {
    Ok(at.may("defer_loading")?.map(|v| v.yes()).transpose()?)
}
fn description(at: &At<'_>) -> Result<Option<String>, Unreadable> {
    Ok(at
        .may("description")?
        .map(|d| d.text().map(String::from))
        .transpose()?)
}
fn function(entry: &At<'_>) -> Result<Function, Unreadable> {
    let f = entry.may("function")?;
    let f = f.as_ref().unwrap_or(entry);
    Ok(Function {
        tool: Tool {
            name: f.field("name")?.text()?.to_owned(),
            description: description(f)?,
            parameters: f
                .may("parameters")?
                .map(|a| a.object().cloned())
                .transpose()?
                .unwrap_or_default(),
        },
        defer: flag(f)?,
    })
}

fn definition(entry: At<'_>) -> Result<Offer, Unreadable> {
    match entry.may("type")?.map(|t| t.text()).transpose()? {
        Some("namespace") => {
            let members = match entry.may("tools")? {
                None => vec![],
                Some(v) => v.list()?.iter().map(function).collect::<Result<_, _>>()?,
            };
            Ok(Offer::Namespace {
                name: entry.field("name")?.text()?.into(),
                description: description(&entry)?.unwrap_or_default(),
                deferred: flag(&entry)?.unwrap_or(false),
                members,
            })
        }
        Some("function") | None => Ok(Offer::Loose(function(&entry)?)),
        Some(other) => Err(bad(entry.way, format!("unknown tool type {other}"))),
    }
}

pub(crate) fn offers(chat: &Conversation) -> Result<Vec<Offer>, Unreadable> {
    let mut result = if let Some(defs) = chat.own.get("tools") {
        if !chat.tools.is_empty() {
            return Err(bad("tools", "supply a single list of tools"));
        }
        defs.at("tools")
            .list()?
            .into_iter()
            .map(definition)
            .collect::<Result<Vec<_>, _>>()?
    } else {
        chat.tools
            .iter()
            .map(|t| {
                Offer::Loose(Function {
                    tool: t.clone(),
                    defer: None,
                })
            })
            .collect()
    };
    match &chat.choice {
        Choice::Never => result.clear(),
        Choice::This(name) => {
            result.retain_mut(|item| match item {
                Offer::Loose(f) => f.tool.name == *name,
                Offer::Namespace {
                    name: ns, members, ..
                } => {
                    members.retain(|f| format!("{ns}.{}", f.tool.name) == *name);
                    !members.is_empty()
                }
            });
            if result.is_empty() {
                return Err(bad("tool_choice", format!("{name} is not offered")));
            }
        }
        Choice::Some if result.is_empty() => return Err(bad("tool_choice", "no function offered")),
        _ => (),
    }
    Ok(result)
}

pub(crate) fn schemas(chat: &Conversation) -> Result<Vec<Tool>, Unreadable> {
    let mut result = Vec::new();
    for item in offers(chat)? {
        match item {
            Offer::Loose(f) => result.push(f.tool),
            Offer::Namespace { name, members, .. } => {
                for mut f in members {
                    f.tool.name = format!("{name}.{}", f.tool.name);
                    result.push(f.tool);
                }
            }
        }
    }
    Ok(result)
}
