<!-- SPDX-License-Identifier: Apache-2.0 -->
# DeepSeek V4.1 Flash 1214

A `deepseek_v41` pack uses BOS 0 and EOS 1. Supply one `--card BUS` per rank in pack order, four, eight or twelve in all. For four or eight cards, [recut the twelve-card pack](../crates/deepseek/README.md) and allow room for the experts in host memory. With those arguments in the shell array `cards`, start the server with

```bash
out/release/honeypot serve "$pack" "${cards[@]}" --kernels "$kernels" \
  --name deepseek-v4.1-flash --serving-tag example-1
```

The optional tag appears in `x-ds-kit` even on errors. Wait for HTTP 200 from `/health`. DeepSeek cannot run on paper. The three-layer checkpoint test under `crates/web/tests/deepseek_cut` exercises the HTTP door separately.

Use `/v1/messages` and `/v1/messages/count_tokens` with the same history and tools. Ephemeral cache hints leave the prompt unchanged. Usage reports actual prefix reuse. Thinking is adaptive, enabled or disabled. A thinking budget means thinking on, `max_tokens` limits both together. Cache TTLs are accepted and change nothing.

For `/v1/chat/completions`, thinking defaults on. Set `reasoning_effort` to `none` to disable it. Low selects 50, medium and high 75, xhigh and max 100. To disable it through `chat_template_kwargs`, set both `thinking` and `enable_thinking` false. Replay either `reasoning` or `reasoning_content`. If both appear they must agree.

Request token IDs with `return_token_ids` and streamed usage with `stream_options.include_usage`. Omitting sampling settings gives temperature 1 over the whole vocabulary. Chat can fill the remaining context. Messages requires positive `max_tokens`. Strict schemas, forced calls and score edits are unsupported. A template `response_format` supplies instructions only.

The reader waits for a complete offered call. A quoted, unknown or interrupted invocation stays visible as text. Up to sixteen histories share a 64 MiB rendered-text allowance. New turns reuse unchanged groups while rechecking which earlier thoughts belong.
