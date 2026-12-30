# Tokenizers and chat forms

Run `./build.sh OUT test -p text` from the repository root. The tests include recorded Muse and Inkling 2 token and chat examples. They need neither a pack nor a card.

Load the tokenizer once with `text::Tokenizer::load(path)?`. Supply `tekken.json` for Nano and `tokenizer.json` for Muse, Inkling 2, Qwen4 or DeepSeek. The shared `text::form` registry accepts `muse`, `muse_glimmer`, `inkling2`, `mistral5` and `deepseek_v41`. Qwen4 supplies its own chat form.

1. Import `text::Form`. Use `prompt` to render the conversation, then open a `reader`. Pass `ends()` to the engine. Muse prompts already begin with the start token.
2. Feed each batch of IDs to `read`. Stop on `Heard.stopped` and drain `end()` even at the length limit. Only `CallEnds` completes a tool call. IDs are local to a conversation.
3. Supply a fixed ISO `current_date` for repeatable Muse prompts or null to omit it. Include prior reasoning in `thinking` only when it should remain in the conversation.

Use `encode_ordinary` for literal spellings of special words. Both `encode` and `plain` recognize added words. Use `encode_with_special_tokens` for the tokenizer file’s post-processor.
