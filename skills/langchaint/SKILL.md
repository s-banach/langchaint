---
name: langchaint
description: >-
  Guide for writing Python applications with langchaint: batch generation with
  durable resume and rate limiting, LLM and tool loops with optional structured
  output, and message/content types. Use when writing, editing, or debugging
  code that imports `langchaint`.
---

# langchaint

Provider-neutral, strictly typed, async-only Python 3.13+ client for LLM applications.
Import core types from `langchaint` and backends from `langchaint.<provider>`:

- `from langchaint.openai import OpenAI` (`langchaint[openai]`)
- `from langchaint.anthropic import Anthropic` (`langchaint[anthropic]`) — `max_completion_tokens` is **required** on `llm(...)` (`bind(max_completion_tokens=None)` raises `ValueError`)
- `from langchaint.gemini import Gemini` (`langchaint[gemini]`)

Key setup rules:
- **Reuse one backend per rate-limit quota**: each backend holds one `SharedBackoff(max_concurrent_requests=8, max_request_starts_per_second=50.0)` and one SDK client. Constructing a backend inside a loop defeats concurrency limits and shared 429 pauses.
- **Uncataloged model IDs**: passing a model ID absent from the bundled catalog raises `ValueError` unless you pass `pricing=` (and `supports_prompt_cache_options=` on `OpenAI.llm`).
- **`LLM` is immutable**: derive variants with `llm.bind(...)` (omitted settings are preserved).
- **`max_requests`** (default `3`) counts **all** attempts per input including the first (`max_requests=1` disables retries).

## 1. Batch Generation

Prefer `generate_many_records` for batch jobs: it returns serializable records in input order, records per-input failures without cancelling siblings, and supports JSONL resume.

```python
from pathlib import Path
from pydantic import BaseModel
from langchaint import SharedBackoff, Usage, to_tables
from langchaint.openai import OpenAI


class Classification(BaseModel):
    label: str
    confidence: float


openai = OpenAI(
    shared_backoff=SharedBackoff(max_concurrent_requests=16, max_request_starts_per_second=20.0),
)
llm = openai.llm(
    "gpt-5.6-terra",
    system_prompt=SHARED_INSTRUCTIONS,
    response_format=Classification,
    automatic_cache_breakpoints=True,
    max_requests=5,
)

records = await llm.generate_many_records(
    prompts,
    resume_path=Path("out.jsonl"),  # parent directory must already exist
    input_ids=input_ids,  # stable unique str per input
    warm_cache=True,  # finish first input needing generation before fanning out
    max_working_seconds_per_input=60,
)

for input_id, record in zip(input_ids, records, strict=True):
    if record.kind == "plain":
        use(input_id, record.output)  # typed as Classification
    else:
        log_failure(input_id, record.kind, record.error_text)

total_usage = Usage.sum_of(record.usage for record in records)
outcome_rows, request_rows = to_tables(records)  # flat dicts joined on outcome_index
```

### Surprising batch behaviors

- **`generate_many`**: returns live `Generation` objects (with provider SDK `.raw`), but **a single failure cancels and awaits all unfinished inputs** before raising `GenerationError`.
- **Concurrency lives on `SharedBackoff`**: `generate_many*` has no `max_concurrency` parameter — tune `SharedBackoff(max_concurrent_requests=...)`.
- **Deadlines**: `max_working_seconds_per_input` on `generate_many*` pauses while waiting in the rate-limit queue. `timeout_seconds` on `generate_one` is wall-clock and includes queue and retry waits.
- **Resume file (`resume_path`)**:
  - **Pass `input_ids` if your inputs may change**: without `input_ids`, inputs match by exact ordered position, so adding, deleting, or reordering any input wipes the file and restarts everything. With `input_ids`, unchanged inputs are reused across edits and reorders.
  - **What reruns on resume**: missing inputs plus retry-exhausted, timeout, and auth errors regenerate (replacing the saved error record). Every other outcome — including refusals, schema violations, and rejected inputs — is **reused**.
  - **What invalidates the file**: changing model, `system_prompt`, `response_format`, or generation params restarts the batch; changing `max_requests` or `SharedBackoff` does not.
  - **No concurrent sharing**: never point two active runs at the same `resume_path`.
  - **Offline reads**: `read_generation_outcome_records(path, response_format=Classification)` loads saved records in input order, omitting unfinished inputs. Pass `response_format` for structured batches.
- **Prompt caching**: `automatic_cache_breakpoints` defaults to `False` on Anthropic and cataloged OpenAI models (Gemini ignores `automatic_cache_breakpoints` and `cache_breakpoint=True`, using server-side implicit caching). On Anthropic and OpenAI, set `automatic_cache_breakpoints=True` — or mark a shared prefix with `TextPart(..., cache_breakpoint=True)` (e.g. `system_prompt=[TextPart(text=..., cache_breakpoint=True)]` on Anthropic batches so unique user prompts are not cached) — and pass `warm_cache=True` so the first request populates the cache before fanning out.
- **Usage & cost**: there is no `input_tokens` field. Counters are disjoint: `input_tokens_cache_read`, `input_tokens_cache_write`, `input_tokens_cache_none`, and derived `input_tokens_total`. `usage` includes billed retries and failed attempts; a nonzero category with no configured rate yields `float("nan")`, never `0.0`.

## 2. Basic LLM Loop (with/without tools, `response_format`)

langchaint leaves agent loops to your code. Write a bounded `for _ in range(max_turns):` loop; tools return data only.

### Without tools

When `tools` is omitted (`None`), `generate_one` returns `PlainGeneration[OutputT]` directly — no `.kind` check needed:

```python
from langchaint import Message, UserMessage

llm = OpenAI().llm("gpt-5.6-terra", system_prompt="Be concise.")  # or response_format=MyModel
messages: list[Message] = [UserMessage(content="Name a city in Norway.")]
gen = await llm.generate_one(messages)
print(gen.output)  # str, or MyModel when response_format=MyModel

messages.append(gen.assistant_message)  # always replay assistant_message, never output
messages.append(UserMessage(content="What is its population?"))
gen = await llm.generate_one(messages)
```

### With tools (and optional `response_format`)

Binding `tools` widens the return type to `PlainGeneration[OutputT] | ToolCallGeneration`. Narrow on `.kind`:

```python
from pydantic import BaseModel
from langchaint import Message, UserMessage, tool
from langchaint.openai import OpenAI


class WeatherArgs(BaseModel):
    city: str


class FinalAnswer(BaseModel):
    answer: str


@tool(description="Return current weather for a city.")
async def get_weather(args: WeatherArgs) -> str:
    return f"18C and clear in {args.city}."


openai = OpenAI()
llm = openai.llm(
    "gpt-5.6-terra",
    system_prompt="Use get_weather when needed, then return FinalAnswer.",
    tools=[get_weather],
    response_format=FinalAnswer,  # omit for plain str output
    automatic_cache_breakpoints=True,  # caches growing conversation prefix
)


async def run_loop(prompt: str, max_turns: int = 10) -> FinalAnswer:
    messages: list[Message] = [UserMessage(content=prompt)]
    for _ in range(max_turns):
        gen = await llm.generate_one(messages)
        match gen.kind:
            case "tool_call":
                messages.append(gen.assistant_message)
                outcomes = await llm.tool_manager.dispatch_many(gen.tool_calls)
                messages.extend(outcome.tool_message for outcome in outcomes)
            case "plain":
                return gen.output
    raise RuntimeError(f"did not finish within {max_turns} turns")
```

### Surprising loop, tool, and error behaviors

- **Always replay `gen.assistant_message`, never `gen.output`**: `assistant_message` preserves reasoning, tool calls, and part boundaries. `gen.output` comes only from the **final** text part (earlier text parts are in `gen.commentary`).
- **`tools` + `response_format` work together**: tool turns return `ToolCallGeneration` (`.tool_calls`, no `.output`); the final turn validates against `response_format` and returns `PlainGeneration[OutputT]`.
- **`tools=[]` vs `tools=None`**: passing `tools=[]` still binds an empty `ToolManager` and keeps the union return type. Use `llm.bind(tools=None)` to drop tools and get `PlainGeneration` directly.
- **Writing tools**: `@tool(description=...)` requires an `async def` taking one Pydantic `BaseModel` arg and returning a `str`, a tuple of content parts, or `ToolReturnExplicit(content=..., is_error=..., app_data=...)` (`app_data` stays application-side on `DispatchHandled.app_data`).
- **`dispatch_many` error handling**:
  - Runs concurrently and preserves `tool_calls` order.
  - Invalid arguments and unknown tool names do **not** raise — they return an error `ToolMessage` you append so the model can self-correct.
  - Exceptions raised inside your tool functions raise `DispatchExceptionGroup` after sibling calls settle (inspect `exc.completed_outcomes` for settled siblings).
- **`tool_choice`**: `"auto"` (default), `"required"`, `"none"`, `SpecificToolChoice(tool_name=...)`, or `AllowedToolsChoice(tool_names=(...), mode="auto" | "required")` (`Anthropic` raises `TypeError` for `AllowedToolsChoice`).
- **Errors & truncation**:
  - `generate_one` raises `GenerationError` (`.kind`, `.error_text`, `.usage`, `.assistant_message`, `.record`). Only transient failures auto-retry.
  - Schema validation failures are not auto-retried; when `err.record.kind == "schema_violation_error"`, inspect `err.record.validation_error_json` and `err.assistant_message` if you want to prompt the model to fix its output.
  - Check `gen.stop_reason` if truncation matters: a response that emitted valid output before hitting `max_completion_tokens` or `refusal` still returns `PlainGeneration` with that `stop_reason`.

## 3. Messages & Content Types

- **Inputs (`GenerationInput`)**: `generate_one` accepts one `GenerationInput`; `generate_many*` accept a sequence of them (`list`/`tuple`, never a bare `str`). Each `GenerationInput` is a plain `str` (shorthand for `[UserMessage(content=s)]`) or a `Sequence[Message]`.
- **No `SystemMessage`**: pass system instructions via `system_prompt=` on `llm(...)` or `llm.bind(...)`.
- **Three message classes**:
  - `UserMessage(content=...)`
  - `AssistantMessage(content=...)` (normally taken from `gen.assistant_message`; `.tool_calls` returns its `ToolCall`s in order)
  - `ToolMessage(tool_call_id=..., content=..., is_error=False)` (helper: `ToolMessage.error(tool_call, content)`)
- **Plain text vs content parts**:
  - Pass a plain `str` for text-only messages and `system_prompt`; use `TextPart` only when mixing text with images or placing a manual `cache_breakpoint=True`.
  - **Multi-part `content` must be a `tuple`, NOT a `list`**: `UserMessage(content=[TextPart(text="hi")])` raises `ValidationError`.
  - Read any message's content uniformly as a tuple via `.content_parts`.
- **Image parts** (valid in `UserMessage` and `ToolMessage`; both accept `cache_breakpoint=False`):
  - `ImagePart(data=b"...", media_type="image/png")` — inline bytes
  - `ImageUrlPart(url="...", media_type=None)` — sent unchanged, never fetched

```python
from langchaint import ImagePart, Message, TextPart, UserMessage
from langchaint import messages_from_json, messages_to_json

messages: list[Message] = [
    UserMessage(
        content=(
            TextPart(text="Describe this image."),
            ImagePart(data=image_bytes, media_type="image/png"),
        )
    )
]
restored = messages_from_json(messages_to_json(messages))  # round-trips types, bytes, raw parts
```

### Cross-provider message gotchas

- **Switching providers mid-conversation**: `AssistantMessage` can hold provider-specific `ReasoningPart` / `RawPart` entries that only the producing provider accepts. Rebuild `AssistantMessage`s (e.g., keeping only `TextPart` and `ToolCall`) before sending history to a different provider.
- **`ToolMessage.is_error`**: `OpenAI` ignores `is_error`, so always describe tool failures in `content`.
- **`ImagePart` media types**: `Anthropic` accepts only `image/gif`, `image/jpeg`, `image/png`, and `image/webp`.
