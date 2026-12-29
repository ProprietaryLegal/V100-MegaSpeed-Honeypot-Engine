# SPDX-License-Identifier: Apache-2.0
"""python paper_clients.py OUT/release/honeypot PACK PORT"""
import json
import sys

import anthropic
import openai
from paper_tools import server

# One pixel, enough to distinguish the picture path from text-only requests.
png = ("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk"
       "+A8AAQUBAScY42YAAAAASUVORK5CYII=")
schema = {"type": "object", "properties": {}, "additionalProperties": False}
fmt = {"type": "json_schema", "json_schema": {"name": "empty", "strict": True, "schema": schema}}
user = [{"role": "user", "content": "Answer with an empty JSON object."}]
# Muse tokenizer words for the user envelope, {}, and the end marker.
bias = {str(i): 100 for i in [328, 76976, 200023, 14488, 200008]}

with server(int(sys.argv[3])) as (_, key, url):
    with openai.OpenAI(api_key=key, base_url=url + "/v1", max_retries=0) as client:
        assert [model.id for model in client.models.list()] == ["muse"]
        picture = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + png}}
        for field, options in [("image_url", {"messages": [{"role": "user", "content": [picture]}]}),
                               ("n", {"messages": user, "n": 2})]:
            try:
                client.chat.completions.create(model="muse", max_tokens=1, **options)
            except openai.BadRequestError as error:
                assert field in error.message and error.type == "invalid_request_error", error
            else:
                raise AssertionError(field)
        for run in range(2):
            chunks = list(client.chat.completions.create(
                model="muse", messages=user, max_tokens=8, temperature=0, stream=True,
                stream_options={"include_usage": True}, logprobs=True, top_logprobs=3,
                logit_bias=bias, response_format=fmt))
            choices = [chunk.choices[0] for chunk in chunks[:-1]]
            assert choices[-1].finish_reason == "stop"
            assert json.loads("".join(c.delta.content or "" for c in choices)) == {}
            log, = [item for c in choices if c.logprobs for item in c.logprobs.content]
            assert log.bytes == [123, 125] and log.top_logprobs[0].token == "{}"
            usage = chunks[-1].usage
            assert usage.completion_tokens == 5
            if run:
                assert 0 < usage.prompt_tokens_details.cached_tokens <= usage.prompt_tokens
        print("OpenAI structured stream, scores, cache reuse, picture and n refusals passed", flush=True)
    with anthropic.Anthropic(api_key=key, base_url=url, max_retries=0) as client:
        image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png}}
        try:
            client.messages.create(model="muse", max_tokens=1, messages=[{"role": "user", "content": [image]}])
        except anthropic.BadRequestError as error:
            assert "image" in error.message and error.body["error"]["type"] == "invalid_request_error", error
        else:
            raise AssertionError("image accepted")
        args = dict(model="muse", messages=user, system=[{"type": "text", "text": "Be brief.",
                    "cache_control": {"type": "ephemeral"}}], thinking={"type": "disabled"})
        count = client.messages.count_tokens(**args).input_tokens
        with client.messages.stream(**args, max_tokens=1, extra_body={"temperature": 0}) as stream:
            message = stream.get_final_message()
        assert message.stop_reason == "max_tokens"
        assert message.usage.input_tokens + message.usage.cache_read_input_tokens == count
        print("Messages image refusal, count and streaming limit passed", flush=True)
