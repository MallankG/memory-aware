# Clients

The service speaks the text part of the OpenAI Chat Completions API.

| Client | State |
| --- | --- |
| OpenAI Python client 3.76.1 | Tested without changes, with a simulated model |
| curl | Tested, with a simulated model |
| Continue 2.0.0 for VS Code | Works in Chat mode, with the 7B model. See below |
| Open WebUI 0.14.3 | Works after one change of its settings, with the 7B model. See below |

Every client needs three things:

| Setting | Value |
| --- | --- |
| Address | `http://127.0.0.1:9000/v1` |
| Key | From `engine key create NAME --class CLASS` |
| Model | The name you gave to `engine serve`, for example `coder` |

The service only answers programs on the same machine. A program in a container counts as another machine.

## Continue

Add the model to `~/.continue/config.yaml`:

```yaml
models:
  - name: Memory-aware coder
    provider: openai
    model: coder
    apiBase: http://127.0.0.1:9000/v1
    apiKey: ${{ secrets.MEMORY_AWARE_KEY }}
    roles:
      - chat
```

Put the key into `~/.continue/.env` as `MEMORY_AWARE_KEY=...`, and reload the VS Code window. Choose **Chat** below the message box. Agent mode was not tried. It uses tools, which the service refuses.

If requests expire, the Mac is probably short of memory. The 7B model and VS Code together leave little of 16 GB. In the test, seven of nine requests waited longer than the 30 seconds of an `interactive` key. Close other programs, or use a key of the class `normal`, which waits up to 2 minutes.

## Open WebUI

Set the address and the key as an OpenAI connection. Then set **Function Calling** to **Legacy**, in the chat controls under Advanced Params. With the default, Open WebUI sends tools and the service answers `tools is supported only as an empty list`.

Run Open WebUI directly on the same computer, for example with `open-webui serve --host 127.0.0.1`. In a container it counts as another machine.

## OpenAI Python client

```python
import os

from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:9000/v1", api_key=os.environ["ENGINE_KEY"])
stream = client.chat.completions.create(
    model="coder",
    messages=[{"role": "user", "content": "Explain git rebase in two sentences."}],
    max_tokens=200,
    stream=True,
)
for chunk in stream:
    if chunk.choices:
        print(chunk.choices[0].delta.content or "", end="", flush=True)
```

Leave out `stream=True` to get the whole reply at once.

## curl

```bash
curl http://127.0.0.1:9000/v1/chat/completions \
  -H "Authorization: Bearer $ENGINE_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model": "coder", "max_tokens": 100, "messages": [{"role": "user", "content": "Say hello."}]}'
```

## See why a request waits

Give the request a name, and ask for queue events:

```bash
curl -N http://127.0.0.1:9000/v1/chat/completions \
  -H "Authorization: Bearer $ENGINE_KEY" \
  -H "Content-Type: application/json" \
  -H "X-Request-ID: my-question" \
  -H "X-Queue-Events: 1" \
  -d '{"model": "coder", "stream": true, "messages": [{"role": "user", "content": "Say hello."}]}'
```

While it waits, lines such as `: queued reason=wait_memory` arrive. Programs that do not know them ignore them. The same request can be looked up and canceled from another terminal:

```bash
curl -H "Authorization: Bearer $ENGINE_KEY" http://127.0.0.1:9000/api/requests/my-question
```

```bash
curl -X DELETE -H "Authorization: Bearer $ENGINE_KEY" http://127.0.0.1:9000/api/requests/my-question
```

A client sees only its own requests. Closing the connection also cancels.

`X-Request-Priority: background` lowers the class of one request. It can never raise it.

## Supported fields

`model`, `messages` with text, `max_tokens` or `max_completion_tokens`, `temperature`, `top_p`, `stop`, `stream` and `stream_options.include_usage`. The default reply limit is 1,024 tokens and the highest is 4,096.

Images, tools, `seed` and several answers per request are not supported. Any other field gives an error that names it, unless it has its neutral value, such as `n` = 1.

## Errors

| Status | Meaning | What to do |
| --- | --- | --- |
| 400 | A field is wrong or not supported | The message names it |
| 401, 403 | The key is wrong or may not do this | Check the key |
| 404 | Unknown model or request | `GET /v1/models` lists the names |
| 409 | The request ID is in use, or the request was canceled | Use a new ID |
| 413 | More than 4 MiB | Send less text |
| 422 | It can never fit the context or the budget | Shorten the prompt or lower `max_tokens` |
| 429 | The queue is full, or the wait was too long | Try again after `Retry-After` seconds |
| 503 | Loading, stopping, or short of memory | Try again later |

If something fails in the middle of a stream, an error event arrives and the stream ends without `[DONE]`. The text until then is incomplete.
