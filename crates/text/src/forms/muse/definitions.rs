// SPDX-License-Identifier: Apache-2.0
use super::{esc, header, words};
use crate::Tool;
use crate::forms::{Layout, dump, quote, tools::Offer};
use std::collections::BTreeSet;
use std::fmt::Write;

fn line(s: &mut String, name: &str, tool: &Tool, defer: bool, short: bool) {
    let desc = tool.description.as_deref().unwrap_or_default();
    write!(s, "\n{{\"name\": {}, \"description\": ", esc(&quote(name))).unwrap();
    if defer {
        let prefix = if short {
            String::new()
        } else {
            format!("{desc} ")
        };
        let desc = format!("{prefix}[deferred: use tool_search to load full schema]");
        write!(s, "{}, \"defer_loading\": true}}", esc(&quote(&desc))).unwrap();
    } else {
        let mut schema = tool.parameters.clone();
        if schema.is_empty() {
            schema.set("type", "object");
            schema.set("properties", json::Object::default());
        }
        if schema.get("additionalProperties").is_none() {
            schema.set("additionalProperties", false);
        }
        write!(
            s,
            "{}, \"parameters\": {}}}",
            esc(&quote(desc)),
            esc(&dump(&schema.into(), Layout::Spaced))
        )
        .unwrap();
    }
}

/// Append schemas in caller order, and return the separately sorted recipient instructions.
pub(super) fn render(s: &mut String, tools: &[Offer], short: bool) -> String {
    let mut names = BTreeSet::new();
    if !tools.is_empty() {
        write!(s, "\n\n{}// Tool metadata", words::TOOL_INTRO).unwrap();
        let mut loose = false;
        let mut schemas = String::new();
        for tool in tools {
            match tool {
                Offer::Loose(f) => {
                    if !loose {
                        s.push_str("\n{\"name\": \"\", \"description\": \"\"}");
                        names.insert(format!("[func_name] (e.g., {})", f.tool.name));
                        loose = true;
                    }
                    line(
                        &mut schemas,
                        &f.tool.name,
                        &f.tool,
                        f.defer == Some(true),
                        short,
                    );
                }
                Offer::Namespace {
                    name,
                    description,
                    deferred,
                    members,
                } => {
                    names.insert(format!("{name}.*"));
                    let mut desc = description.clone();
                    if *deferred {
                        if short {
                            desc = "[deferred: use tool_search to load descriptions and schemas]"
                                .into();
                        } else {
                            if !desc.is_empty() {
                                desc.push(' ');
                            }
                            desc.push_str("[deferred: use tool_search to discover functions]");
                        }
                    }
                    write!(
                        s,
                        "\n{{\"name\": {}, \"description\": {}",
                        esc(&quote(name)),
                        esc(&quote(&desc))
                    )
                    .unwrap();
                    if *deferred {
                        s.push_str(", \"has_deferred_functions\": true");
                    }
                    s.push('}');
                    let inherits = members.iter().any(|m| m.defer != Some(false));
                    for m in members {
                        let eager = inherits && m.defer == Some(false);
                        if !deferred || eager || short {
                            let defer = if *deferred {
                                !eager
                            } else {
                                m.defer == Some(true)
                            };
                            line(
                                &mut schemas,
                                &format!("{name}.{}", m.tool.name),
                                &m.tool,
                                defer,
                                short,
                            );
                        }
                    }
                }
            }
        }
        write!(
            s,
            "\n// Function schemas{schemas}\n\n{}",
            words::TOOL_EXAMPLES
        )
        .unwrap();
    }
    let mut routes = String::from(words::RECIPIENTS);
    if !tools.is_empty() {
        routes.push_str(words::TOOL_ROUTE);
    }
    routes.push_str(words::FINAL);
    routes.push_str("\n# Valid recipients: \"self\", \"commentary\"");
    for name in names {
        write!(routes, ", \"{}\"", header(&name)).unwrap();
    }
    routes.push_str(", \"user\".");
    routes
}
