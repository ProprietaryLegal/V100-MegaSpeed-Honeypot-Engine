# Using Honeypot over HTTP

Set `PACK` to a one-card Muse text pack. `--card paper` runs it on the CPU with drafts off.

```sh
out/release/honeypot serve "$PACK" --card paper --name muse --port 8000
```

Then, in another window:

```sh
curl -sS http://127.0.0.1:8000/health
curl -N http://127.0.0.1:8000/v1/chat/completions --json \
  '{"model":"muse","messages":[{"role":"user","content":"Hello"}],"max_tokens":64,"stream":true}'
```

Use `http://127.0.0.1:8000/v1` as the OpenAI base URL and
`http://127.0.0.1:8000` for Anthropic. The default listener is local.
Set `HONEYPOT_API_KEY` before starting to require a key. The command-line
`--api-key` takes precedence and can appear in process listings. Send one
`Authorization: Bearer …` or `x-api-key` header per request. Only health is
public when a key is set. The listener speaks plain HTTP/1.1.

## Routes

Send UTF-8 JSON for POST. Use the model ID from the listing. You may omit
`model` when exactly one model is served.

| Request | What you get |
|---|---|
| GET `/health` | 200 when ready, 503 while starting or on a fault. Before the weights are loaded a connection may wait for its answer |
| GET `/v1/models` | Model IDs and maximum context lengths |
| GET `/metrics` | Prometheus counts for requests, errors, answers and tokens |
| POST `/tokenize` | Send `prompt` text or Chat messages. Text is taken as it stands, with no word before it. Returns `tokens`, `count`, `max_model_len` |
| POST `/detokenize` | Send `tokens`, one array of IDs. Returns `prompt` |
| POST `/v1/completions` | One text prompt or one array of IDs. Default limit 16 new tokens |
| POST `/v1/chat/completions` | System, developer, user, assistant and tool messages |
| POST `/v1/messages` | Anthropic Messages. Supply `max_tokens`. Put `system` outside the messages |
| POST `/v1/messages/count_tokens` | Messages input count before subtracting cache hits |
| POST `/v1/messages/tokenize` | The same input as token IDs |
| POST `/v1/responses` | One string `input`, optional `instructions` and `max_output_tokens`. One buffered reply |

Chat and Messages support text blocks, tools and tool results. On Muse,
select a function by name or request `required` (Chat) or `any` (Messages).
Use `auto` for free choice or `none` to disable calls. Set
`parallel_tool_calls:false` or `tool_choice.disable_parallel_tool_use:true`
for a single call. Strict tools need supported argument schemas.
Check the stop reason before executing a call. Discard partial arguments.

## Options and boundaries

* Set `temperature` to zero for greedy selection. Sampling accepts `top_p`,
  `top_k`, `min_p` and `seed`. Chat and Completions also take `logit_bias`,
  presence, frequency and repetition penalties. Supply one of `max_tokens`
  and `max_completion_tokens`. Context space also limits the answer.
* DeepSeek draws at a temperature with `top_p` 1, `top_k` 0 and `min_p` 0 only, and refuses edits of
  scores, constraints and log probabilities.
* Chat supports `logprobs:true` and `top_logprobs` from 0 to 20. Completions
  takes a numeric `logprobs` from 0 to 5. `return_tokens_as_token_ids` names
  scores by ID. `return_token_ids:true` adds prompt and generated IDs.
  Concatenate streamed IDs in order, including those on the finish chunk.
  A streamed ID comes with the step that made it, as in vLLM. If the word has
  no text yet (half a character, a hidden mark), the text of its part is empty.
  The IDs and scores of a streamed part belong to each other, one score an ID.
* Completions leaves the script's own words (such as `<|start|>`) out of the
  text. Send `skip_special_tokens:false` to see them. Their IDs and scores
  come either way.
* Chat and Completions accept one `stop` string or up to four. Messages
  takes `stop_sequences`. Matched text is withheld. `ignore_eos:true`
  on Chat or Completions continues through model end markers.
* Muse Chat accepts `response_format` with `text`, `json_object` or
  `json_schema`. Messages uses `output_config.format` with `json_schema`.
  Chat and Completions also accept one of `guided_json`, `guided_regex`
  and `guided_choice`. See [grammar limits](grammar.md). Constrained answers
  reject stop strings and `ignore_eos`. A length limit can still cut JSON short.
* Chat takes `reasoning_effort`. Messages takes disabled, enabled or adaptive
  thinking and `output_config.effort`. A signature identifies local thinking
  only. A thinking budget means thinking on: `max_tokens` limits both together.
* Cache reuse is automatic. Messages accepts cache hints, with a TTL or
  without, and decides itself how long a prefix stays. OpenAI usage includes cached tokens in the prompt count. Messages
  reports them separately as `cache_read_input_tokens`. User, metadata and
  safety labels have no effect on generation or retention.

**Refused.** Multiple answers (`n` must be 1), prompt batches, echo, stored
responses, Responses streaming or history, non-auto service tiers, cache keys
or retention settings, audio, video, remote images and unknown request fields.

**Pictures.** Muse, Qwen4 and DeepSeek answer about PNG, JPEG, GIF and WebP files when
the pack has their picture weights: `PICTURES=1` before `scripts/muse.sh`, `scripts/qwen4.sh` or
`scripts/deepseek.sh` makes such a pack (Qwen4 on four cards, DeepSeek on twelve). Send pictures inside the request, as a `data:` address
in Chat or as base64 in Messages, in a user's turn or in a tool's result. Counts
and `/tokenize` include the rows of each picture. A pack without picture weights
refuses them by name.

## Reading a reply

Set `stream:true` for server-sent events. OpenAI streams finish with
`[DONE]`. For usage, add `stream_options:{"include_usage":true}`. The usage
chunk has no choices. With `"continuous_usage_stats":true` beside it every chunk
tells the count so far, as in vLLM. Messages ends with `message_stop`. During long reads,
expect a comment or Messages ping about every ten seconds. Buffered replies
can wait silently. Treat an error event, premature EOF or missing final marker
as failure, even after HTTP 200. Check `length`, `max_tokens` or Responses
`incomplete` before using a partial result.

**Limits.** The server accepts 256 simultaneous connections, including idle
ones. Each has a thread. An embedder can set `Door::with_connection_limit`.
A full listener sends 503 with `Retry-After: 1` and closes. A full engine
returns 429 for OpenAI or 529 for Messages. Headers have 64 KiB, the body
32 MiB and the entire upload 60 seconds. Idle sockets expire. A stalled write
has a 750 ms socket timeout. Use Content-Length or chunked transfer, never
both. Expect 100-continue and ordered pipelining are supported. Keep the
sending side open during generation. Closing it cancels the answer.

Framing errors close the connection. A complete invalid JSON request can
be followed by another request. Read `error.message` and, where present,
`error.param`. Messages errors also carry top-level `type:"error"`.
