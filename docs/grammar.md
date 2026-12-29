# A form for the answer

The CPU parser turns a form into the set of allowed next tokens.

## Using it

Build `Words::new(&tokenizer)` once per model. Compile a request with `Grammar::json_schema(&value)?`, `json_object()`, `regex(pattern)?` or `one_of(&choices)?`. For Muse chat, wrap the final grammar with `.muse_final()?` or use `Grammar::muse_tool(&tool)?` for one named strict call. Start just after the prompt's assistant marker. Self and commentary messages are free through `<|eom|><|start|>assistant`. The recipient then selects the constrained user message or ATEM invocation. The caller owns end words.

1. Web should compile the form and put `grammar.start(&words)` on `talk::Question`. Keep the real tokenizer beside the chat form. Carry that state with the chat through desk. A clone shares the parser, stack and per-answer cache.
2. For each draft row, call `state.may(&mut row)` with exactly `words.mask_len()` u64s. Word `i` uses bit `i % 64` of element `i / 64`. Override every end bit with `state.can_end()`. Write the rows little-endian through `model::Letter::put`. Draw must exclude clear bits before greedy or sampled selection. An empty row is a fault.
3. Advance each branch with `state.take(word)`. Reject `None`. Keep only the accepted branch. Offer `state.forced()` bytes as drafts, checking the full token including any overhang. A length limit or stop string before acceptance is incomplete.

## How it works

A byte trie shares token prefixes. Precomputed bitsets handle plain text, character budgets and control boundaries. The parser keeps alternative stacks, tracks used keys, decodes UTF-8 and JSON escapes across words, and compares decimal digits without floats. Spaces, tabs, CR and LF are free at JSON boundaries. Keys may come in any order. This preserves compact and indented replies. The design draws on [llguidance](https://guidance-ai.github.io/blog/llguidance-making-structured-outputs-go-brrr/), [XGrammar](https://arxiv.org/abs/2411.15100) and [OpenAI's decoding notes](https://openai.com/index/introducing-structured-outputs-in-the-api/).

## Limits

Draft 2020-12 with format assertions. Supports types, properties, required, additional properties, item and property counts, prefix items, enum, const, anyOf, provably disjoint oneOf, allOf, local recursive pointers, bounds, lengths and patterns. Formats are date, time, date-time, duration, email, IPv4, IPv6 and UUID. Regex matches the whole answer. Schema patterns search decoded strings. Unsupported keywords, external references, ambiguous oneOf, backreferences, lookaround and Unicode property escapes give a location error.

JSON has the engine's 128-level limit. ATEM needs a closed argument object and unambiguous string declarations. Escape literal Muse control prefixes in JSON. Complex intersections, numeric and format prefixes can still run out of continuations. Always check the row and final acceptance. The cache grows with distinct states. Broad patterns can require a full trie walk.

Run `./build.sh OUT test -p grammar`. The release example `check` takes the tokenizer path followed by `suite <validation/tests>`, `bench <muse.streams>` or `bounded <muse.streams>`. Run `crates/grammar/tests/walk.py` with the example binary and tokenizer with Python and `jsonschema`.
