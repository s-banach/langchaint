"""Implement Gemini `generateContent` through the google-genai SDK."""

import json
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Literal, TypeGuard, TypeIs, override

from google import genai
from google.genai import _api_client, _common, errors, models, types
from pydantic import BaseModel, TypeAdapter, ValidationError

from langchaint.adapter import (
    REASONING_PART_SEPARATOR,
    Adapter,
    AdapterStream,
    AllowedToolsChoice,
    Binding,
    BoundAdapter,
    FinishedResponse,
    ReasoningDelta,
    Refusal,
    RejectedMessages,
    RequestFailure,
    RequestParams,
    ResponseIdentity,
    SpecificToolChoice,
    StreamItem,
    ToolChoice,
    _RejectedMessagesError,
    narrowed_request_params,
    reject_extra_body_keys_the_adapter_populates,
    request_failure_from_response,
    retry_after_seconds_from_headers,
    sdk_retry_decision,
)
from langchaint.billing.pricing import (
    UNPRICED_TOKEN_RATES,
    LongContextPricing,
    ProviderBilling,
    TokenRates,
    billing_at_rates,
    invocation_cost_in_usd,
    require_stated_rate,
)
from langchaint.common.exceptions import StreamProtocolError
from langchaint.common.json_schema import without_schema_titles
from langchaint.common.messages import (
    AssistantMessage,
    AssistantPart,
    Message,
    RawPart,
    ReasoningPart,
    StopReason,
    TextPart,
    ToolCall,
    ToolMessage,
    UserMessage,
)

_PAUSE_STATUSES = frozenset({429, 503})
"""429 RESOURCE_EXHAUSTED and 503 UNAVAILABLE pause every request sharing the rate-limit quota.

Source: https://ai.google.dev/gemini-api/docs/troubleshooting, read 2026-08-03.
"""

type GeminiServiceTier = Literal["flex", "standard", "priority"]
"""What a request may ask for: the SDK ServiceTier wire values except "unspecified" (google-genai 3.0.0).

"unspecified" is the SDK's "Default service tier, which is standard."
"""

type GeminiReportedServiceTier = Literal[
    "ON_DEMAND", "ON_DEMAND_PRIORITY", "ON_DEMAND_FLEX", "PROVISIONED_THROUGHPUT"
]
"""The `usage_metadata.traffic_type` values with pricing fields in `GeminiPricingTable`.

`GeminiPricingTable` has one rates field per value.
The SDK's open enum also constructs unknown values (google-genai 3.0.0).
The request and response tier vocabularies share no value.
"""

_ON_DEMAND_TIER: GeminiReportedServiceTier = "ON_DEMAND"

_VERTEX_PROVIDER_NAME = "gcp.vertex_ai"

_REFUSAL_FINISH_REASONS = frozenset({
    types.FinishReason.SAFETY,
    types.FinishReason.RECITATION,
    types.FinishReason.BLOCKLIST,
    types.FinishReason.PROHIBITED_CONTENT,
    types.FinishReason.SPII,
    types.FinishReason.IMAGE_SAFETY,
    types.FinishReason.IMAGE_PROHIBITED_CONTENT,
    types.FinishReason.IMAGE_RECITATION,
    types.FinishReason.MODEL_ARMOR,
})
"""The finish reasons where the model or a filter declined to answer: the assistant message is a refusal."""

_FINISHED_FINISH_REASONS = (
    frozenset({types.FinishReason.STOP, types.FinishReason.MAX_TOKENS}) | _REFUSAL_FINISH_REASONS
)
"""The finish reasons langchaint can read a finished assistant message from; langchaint cannot continue from others."""

_SUPPORTED_PROVIDER_EXECUTED_TOOL_FIELDS = frozenset({
    "code_execution",
    "file_search",
    "google_maps",
    "google_search",
    "url_context",
})
_CHARGED_PROVIDER_EXECUTED_TOOL_FIELDS = frozenset({"google_maps", "google_search"})


def _populated_provider_executed_tool_fields(tool: types.Tool) -> frozenset[str]:
    """Return every populated field after `types.Tool` normalization.

    Raises:
        ValueError: no field is populated or an unsupported field is populated.
            Also raised when Google Search enables image search.
    """
    populated_fields = frozenset(
        field_name for field_name, field_value in tool if field_value is not None
    )
    if not populated_fields or not populated_fields <= _SUPPORTED_PROVIDER_EXECUTED_TOOL_FIELDS:
        raise ValueError("Gemini provider_executed_tools contain an unsupported field")
    google_search = tool.google_search
    if (
        google_search is not None
        and google_search.search_types is not None
        and google_search.search_types.image_search is not None
    ):
        raise ValueError("Gemini provider_executed_tools do not support image search")
    return populated_fields


def _normalize_provider_executed_tools(
    provider_executed_tools: tuple[Mapping[str, object], ...],
) -> tuple[tuple[types.Tool, ...], frozenset[str]]:
    """Normalize every mapping and return every populated provider-executed tool field.

    Raises:
        pydantic.ValidationError: a mapping fails `types.Tool` validation.
        ValueError: `_populated_provider_executed_tool_fields` rejects a normalized tool.
    """
    normalized_tools: list[types.Tool] = []
    populated_fields: set[str] = set()
    for provider_executed_tool in provider_executed_tools:
        normalized_tool = types.Tool.model_validate(provider_executed_tool)
        normalized_tools.append(normalized_tool)
        populated_fields.update(_populated_provider_executed_tool_fields(normalized_tool))
    return tuple(normalized_tools), frozenset(populated_fields)


@dataclass(frozen=True, kw_only=True)
class GeminiRates:
    """One token rate per category Gemini bills on a request at one served tier.

    Each rate is in USD per million tokens and has the name of the `Usage` counter it prices.
    Pass NaN for an unknown rate.
    A nonzero counter in that category then costs NaN, and a zero counter costs zero.
    """

    input_tokens_cache_none: float
    input_tokens_cache_read: float
    output_tokens: float

    def token_rates(self) -> TokenRates:
        """Return the rates with a NaN cache-write rate.

        The cache-write counter of a Gemini response is always zero, so it costs zero.
        """
        return TokenRates(
            input_tokens_cache_read=self.input_tokens_cache_read,
            input_tokens_cache_write=float("nan"),
            input_tokens_cache_none=self.input_tokens_cache_none,
            output_tokens=self.output_tokens,
        )


@dataclass(frozen=True, kw_only=True)
class GeminiPricingTable:
    """Gemini rates and modifiers for one model.

    Each rates field corresponds to the uppercase `traffic_type` value, such as `on_demand` for `ON_DEMAND`.
    A response that reports no `traffic_type` uses the `on_demand` rates.
    Developer API responses report no `traffic_type`, so they use the `on_demand` rates.
    A response at a tier without rates costs NaN in every nonzero token category.
    `long_context` prices a request whose `prompt_token_count` exceeds its threshold.
    The per-query prices apply at every tier.
    A `None` per-query price makes a nonzero query count cost NaN.
    """

    on_demand: GeminiRates
    on_demand_priority: GeminiRates | None = None
    on_demand_flex: GeminiRates | None = None
    provisioned_throughput: GeminiRates | None = None
    long_context: LongContextPricing | None = None
    google_search_usd_per_query: float | None = None
    google_maps_usd_per_query: float | None = None

    def rates_for(self, *, service_tier: str, prompt_token_count: int) -> TokenRates:
        """Select the token rates for the reported `service_tier` and the request's `prompt_token_count`."""
        match service_tier:
            case "ON_DEMAND":
                gemini_rates = self.on_demand
            case "ON_DEMAND_PRIORITY":
                gemini_rates = self.on_demand_priority
            case "ON_DEMAND_FLEX":
                gemini_rates = self.on_demand_flex
            case "PROVISIONED_THROUGHPUT":
                gemini_rates = self.provisioned_throughput
            case _:
                gemini_rates = None
        if gemini_rates is None:
            return UNPRICED_TOKEN_RATES
        rates = gemini_rates.token_rates()
        if self.long_context is None:
            return rates
        return self.long_context.applied_to(rates, prompt_tokens=prompt_token_count)


def _is_gemini_3_or_newer(model: str) -> bool:
    """Return whether `model` names a Gemini 3 or newer model identifier."""
    model_id = model.rsplit("/", 1)[-1]
    if not model_id.startswith("gemini-"):
        return False
    major_digits = model_id.removeprefix("gemini-").split("-", 1)[0].split(".", 1)[0]
    return major_digits.isascii() and major_digits.isdigit() and int(major_digits) >= 3


def _require_provider_executed_tool_support(
    *,
    model: str,
    pricing: GeminiPricingTable,
    provider_executed_tool_fields: frozenset[str],
) -> None:
    """Require Gemini 3 or newer and a stated per-query price for each bound charged tool.

    Raises:
        ValueError: the model is not Gemini 3 or newer.
            Also raised when a bound charged tool has no stated price.
    """
    if provider_executed_tool_fields and not _is_gemini_3_or_newer(model):
        raise ValueError("Gemini provider_executed_tools require a Gemini 3 or newer model")
    if "google_search" in provider_executed_tool_fields:
        require_stated_rate(
            rate_name="google_search_usd_per_query", rate=pricing.google_search_usd_per_query
        )
    if "google_maps" in provider_executed_tool_fields:
        require_stated_rate(
            rate_name="google_maps_usd_per_query", rate=pricing.google_maps_usd_per_query
        )


def _priced_tier(traffic_type: types.TrafficType | None) -> str:
    """Return the tier that selects the rates: what the response reports, "ON_DEMAND" where it reports none.

    TRAFFIC_TYPE_UNSPECIFIED counts as reporting none: it is the proto zero value, not a tier.
    The Developer API reports the served tier in `usageMetadata.serviceTier` instead, which google-genai 3.0.0 drops.
    Price Developer API responses by that field once the SDK models it.
    """
    if traffic_type is None or traffic_type == types.TrafficType.TRAFFIC_TYPE_UNSPECIFIED:
        return _ON_DEMAND_TIER
    return traffic_type.value


def _billing_from_usage(
    usage_metadata: types.GenerateContentResponseUsageMetadata | None,
    pricing: GeminiPricingTable,
    *,
    provider_executed_tool_cost_in_usd: float,
) -> ProviderBilling:
    """Price the reported counters at the rates the served tier selects.

    prompt_token_count includes cached_content_token_count (google-genai 3.0.0 field description).
    This includes implicit cache reads (https://ai.google.dev/gemini-api/docs/caching, read 2026-08-03).
    Their difference is input_tokens_cache_none.
    thoughts_token_count is outside candidates_token_count.
    output_tokens is their sum, and output_tokens_reasoning is thoughts_token_count.
    Source: google-genai 3.0.0 total_token_count field description.
    tool_use_prompt_token_count is outside prompt_token_count and uses the uncached input rate.
    Long-context pricing compares prompt_token_count with its threshold, so tool-use input does not count toward it.
    None usage_metadata bills zero counters at the "ON_DEMAND" rates.

    Raises:
        pydantic.ValidationError: the counters leave a category negative.
    """
    counters = (
        usage_metadata
        if usage_metadata is not None
        else types.GenerateContentResponseUsageMetadata()
    )
    service_tier = _priced_tier(counters.traffic_type)
    prompt_token_count = counters.prompt_token_count or 0
    input_tokens_cache_read = counters.cached_content_token_count or 0
    output_tokens_reasoning = counters.thoughts_token_count or 0
    return ProviderBilling(
        billing=billing_at_rates(
            pricing.rates_for(service_tier=service_tier, prompt_token_count=prompt_token_count),
            service_tier=service_tier,
            input_tokens_cache_read=input_tokens_cache_read,
            input_tokens_cache_write=0,
            input_tokens_cache_none=prompt_token_count
            - input_tokens_cache_read
            + (counters.tool_use_prompt_token_count or 0),
            output_tokens=(counters.candidates_token_count or 0) + output_tokens_reasoning,
            output_tokens_reasoning=output_tokens_reasoning,
            provider_executed_tool_cost_in_usd=provider_executed_tool_cost_in_usd,
        ),
        usage_raw=usage_metadata,
    )


_PROVIDER_FIELD_BY_TOOL_TYPE = {
    types.ToolType.GOOGLE_SEARCH_WEB: "google_search",
    types.ToolType.GOOGLE_MAPS: "google_maps",
    types.ToolType.URL_CONTEXT: "url_context",
    types.ToolType.FILE_SEARCH: "file_search",
}


def _provider_executed_tool_calls(parts: Sequence[types.Part]) -> list[types.ToolCall]:
    """Return the server-side tool calls among `parts`."""
    return [part.tool_call for part in parts if part.tool_call is not None]


_QUERIES_ADAPTER: TypeAdapter[list[str]] = TypeAdapter(list[str])


def _queries_from_tool_call(tool_call: types.ToolCall, *, maps: bool) -> list[str] | None:
    """Read validated query evidence, or return None for malformed evidence."""
    if tool_call.args is None:
        return None
    try:
        queries = _QUERIES_ADAPTER.validate_python(tool_call.args.get("queries"), strict=True)
    except ValidationError:
        return None
    if maps and not all(queries):
        return None
    return queries


def _provider_executed_tool_cost_in_usd(
    provider_executed_tool_calls: Sequence[types.ToolCall],
    *,
    pricing: GeminiPricingTable,
    provider_executed_tool_fields: frozenset[str],
    billing_complete: bool,
) -> float:
    """Price the Search and Maps calls in one assembled response."""
    if (
        not billing_complete
        and provider_executed_tool_fields & _CHARGED_PROVIDER_EXECUTED_TOOL_FIELDS
    ):
        return float("nan")
    search_queries: set[str] = set()
    maps_query_count = 0
    for tool_call in provider_executed_tool_calls:
        provider_field = (
            None
            if tool_call.tool_type is None
            else _PROVIDER_FIELD_BY_TOOL_TYPE.get(tool_call.tool_type)
        )
        if provider_field is None or provider_field not in provider_executed_tool_fields:
            return float("nan")
        if provider_field == "google_search":
            queries = _queries_from_tool_call(tool_call, maps=False)
            if queries is None:
                return float("nan")
            search_queries.update(query for query in queries if query)
        elif provider_field == "google_maps":
            queries = _queries_from_tool_call(tool_call, maps=True)
            if queries is None:
                return float("nan")
            maps_query_count += len(queries)
    return invocation_cost_in_usd(
        len(search_queries),
        usd_per_invocation=pricing.google_search_usd_per_query,
    ) + invocation_cost_in_usd(
        maps_query_count,
        usd_per_invocation=pricing.google_maps_usd_per_query,
    )


def _billing_from_provider_evidence(
    usage_metadata: types.GenerateContentResponseUsageMetadata | None,
    provider_executed_tool_calls: Sequence[types.ToolCall],
    pricing: GeminiPricingTable,
    *,
    provider_executed_tool_fields: frozenset[str] = frozenset(),
    billing_complete: bool = True,
) -> ProviderBilling:
    """Price token counters and assembled provider-executed tool evidence."""
    return _billing_from_usage(
        usage_metadata,
        pricing,
        provider_executed_tool_cost_in_usd=_provider_executed_tool_cost_in_usd(
            provider_executed_tool_calls,
            pricing=pricing,
            provider_executed_tool_fields=provider_executed_tool_fields,
            billing_complete=billing_complete,
        ),
    )


def _billing_from_response(
    response: types.GenerateContentResponse,
    pricing: GeminiPricingTable,
    *,
    provider_executed_tool_fields: frozenset[str] = frozenset(),
    billing_complete: bool = True,
) -> ProviderBilling:
    """Price token counters and provider evidence from the response's candidate."""
    return _billing_from_provider_evidence(
        response.usage_metadata,
        _provider_executed_tool_calls(_candidate_parts(response)),
        pricing,
        provider_executed_tool_fields=provider_executed_tool_fields,
        billing_complete=billing_complete,
    )


def _tool_call_from(function_call: types.FunctionCall) -> ToolCall:
    """Build the neutral ToolCall, synthesizing the id from the name when the provider sent none.

    An absent FunctionCall.name becomes an empty string and fails during dispatch or replay.
    """
    name = function_call.name or ""
    return ToolCall(
        id=function_call.id or name,
        name=name,
        args_json=json.dumps(function_call.args or {}),
    )


def _assistant_message_from(provider_content: types.Content | None) -> AssistantMessage:
    """Build `AssistantMessage` from candidate parts in order.

    Thought or signed parts become replayable `ReasoningPart` values.
    Signed answer text and function calls also produce `TextPart` or `ToolCall`.
    Unmodeled parts become replayable `RawPart` values.
    Empty answer text preserves its complete text-part boundary.
    Missing provider parts produce empty assistant content.
    """
    wire_parts = (
        provider_content.parts
        if provider_content is not None and provider_content.parts is not None
        else []
    )
    content: list[AssistantPart] = []
    for part in wire_parts:
        carries_reasoning = part.thought or part.thought_signature is not None
        if carries_reasoning:
            content.append(
                ReasoningPart(
                    raw=part.model_dump(mode="json", exclude_none=True),
                    text=(part.text or None) if part.thought else None,
                )
            )
        if part.function_call is not None:
            content.append(_tool_call_from(part.function_call))
        elif part.text is not None:
            if not part.thought:
                content.append(TextPart(text=part.text))
        elif not carries_reasoning:
            content.append(RawPart(raw=part.model_dump(mode="json", exclude_none=True)))
    return AssistantMessage(content=tuple(content))


def _function_call_from(tool_call: ToolCall) -> types.FunctionCall:
    """Convert one ToolCall back to its wire form, omitting an id that was synthesized from the name.

    Raises:
        _RejectedMessagesError: args_json does not contain a JSON object.
        json.JSONDecodeError: args_json is not valid JSON.
    """
    args = json.loads(tool_call.args_json)
    if not isinstance(args, dict):
        raise _RejectedMessagesError(
            f"a tool call's args_json must hold a JSON object to go on the Gemini wire, not {type(args).__name__}"
        )
    return types.FunctionCall(
        id=None if tool_call.id == tool_call.name else tool_call.id,
        name=tool_call.name,
        args=args,
    )


def _part_from_dump(raw: Mapping[str, object], *, part_description: str) -> types.Part:
    """Restore one stored raw dump to the Part that produced it, byte-identical.

    `model_validate_json` reverses the JSON-mode dump stored by `_assistant_message_from`.
    `part_description` names the `ReasoningPart` or `RawPart`.

    Raises:
        _RejectedMessagesError: raw does not restore to a Part.
    """
    try:
        return types.Part.model_validate_json(json.dumps(raw))
    except (TypeError, ValueError) as not_a_part:
        raise _RejectedMessagesError(
            f"{part_description} does not restore to a Gemini Part, so it cannot be sent: {not_a_part}"
        ) from not_a_part


def _matches_replayed_part_payload(part: AssistantPart, replayed_part: types.Part) -> bool:
    """Whether AssistantPart repeats payload already carried by replayed_part.

    _assistant_message_from pairs a signature-carrying part with the ToolCall or TextPart that holds its payload.
    A part without a match goes on the wire itself.
    """
    function_call = replayed_part.function_call
    if part.kind == "tool_call" and function_call is not None:
        name = function_call.name or ""
        try:
            args: object = json.loads(part.args_json)
        except json.JSONDecodeError:
            return False
        return (
            part.name == name
            and part.id == (function_call.id or name)
            and args == (function_call.args or {})
        )
    if part.kind == "text":
        return part.text == replayed_part.text
    return False


def _assistant_wire_parts(assistant_message: AssistantMessage) -> list[types.Part]:
    """Convert one AssistantMessage to wire parts in `content` order.

    A ReasoningPart restores its source Part.
    A following AssistantPart with the same payload is skipped.
    A RawPart restores the same way and carries no such pair.

    Raises:
        _RejectedMessagesError: Stored raw data does not restore to a Gemini Part, or args_json is not an object.
        json.JSONDecodeError: a tool call's args_json is not valid JSON.
    """
    wire_parts: list[types.Part] = []
    replayed_part_with_paired_payload: types.Part | None = None
    for part in assistant_message.content_parts:
        if replayed_part_with_paired_payload is not None:
            replayed_part = replayed_part_with_paired_payload
            replayed_part_with_paired_payload = None
            if _matches_replayed_part_payload(part, replayed_part):
                continue
        match part.kind:
            case "text":
                wire_parts.append(types.Part(text=part.text))
            case "tool_call":
                wire_parts.append(types.Part(function_call=_function_call_from(part)))
            case "reasoning":
                replayed_part = _part_from_dump(part.raw, part_description="a ReasoningPart")
                wire_parts.append(replayed_part)
                if replayed_part.function_call is not None or (
                    replayed_part.text is not None and not replayed_part.thought
                ):
                    replayed_part_with_paired_payload = replayed_part
            case "raw":
                wire_parts.append(_part_from_dump(part.raw, part_description="a RawPart"))
    return wire_parts


def _inline_part(data: bytes, media_type: str) -> types.Part:
    return types.Part(inline_data=types.Blob(data=data, mime_type=media_type))


def _inline_function_response_part(data: bytes, media_type: str) -> types.FunctionResponsePart:
    return types.FunctionResponsePart(
        inline_data=types.FunctionResponseBlob(data=data, mime_type=media_type)
    )


def _user_parts(user_message: UserMessage) -> list[types.Part]:
    """Convert one UserMessage's content to wire parts.

    ImagePart and AudioPart use Part.inline_data.
    ImageUrlPart uses Part.file_data.
    """
    wire_parts: list[types.Part] = []
    for part in user_message.content_parts:
        match part.kind:
            case "text":
                wire_parts.append(types.Part(text=part.text))
            case "image" | "audio":
                wire_parts.append(_inline_part(part.data, part.media_type))
            case "image_url":
                wire_parts.append(
                    types.Part(
                        file_data=types.FileData(
                            file_uri=part.url,
                            mime_type=part.media_type,
                        )
                    )
                )
    return wire_parts


def _function_response_part(
    tool_message: ToolMessage, tool_call_names: Mapping[str, str]
) -> types.Part:
    """Convert one ToolMessage to its function_response part.

    FunctionResponse.response stores concatenated TextPart.text under "output" or "error".
    ImagePart and AudioPart use FunctionResponsePart.inline_data.
    ImageUrlPart uses FunctionResponsePart.file_data.
    FunctionResponse.id is omitted when it equals the recovered ToolCall.name.

    Raises:
        _RejectedMessagesError: ToolMessage.tool_call_id matches no earlier ToolCall.id.
            FunctionResponse.name cannot be recovered in that case.
    """
    name = tool_call_names.get(tool_message.tool_call_id)
    if name is None:
        raise _RejectedMessagesError(
            f"tool_call_id {tool_message.tool_call_id!r} matches no ToolCall.id in an earlier assistant message, so FunctionResponse.name cannot be recovered"
        )
    function_response_parts: list[types.FunctionResponsePart] = []
    texts: list[str] = []
    for part in tool_message.content_parts:
        match part.kind:
            case "text":
                texts.append(part.text)
            case "image" | "audio":
                function_response_parts.append(
                    _inline_function_response_part(part.data, part.media_type)
                )
            case "image_url":
                function_response_parts.append(
                    types.FunctionResponsePart(
                        file_data=types.FunctionResponseFileData(
                            file_uri=part.url,
                            mime_type=part.media_type,
                        )
                    )
                )
    text = "".join(texts)
    return types.Part(
        function_response=types.FunctionResponse(
            id=None if tool_message.tool_call_id == name else tool_message.tool_call_id,
            name=name,
            response={"error" if tool_message.is_error else "output": text},
            parts=function_response_parts or None,
        )
    )


def _wire_contents(messages: Sequence[Message]) -> list[types.Content]:
    """Convert messages to wire contents.

    Consecutive ToolMessage values form one user-role Content.
    Assistant messages supply ToolCall names for later FunctionResponse values.

    Raises:
        _RejectedMessagesError: A message is unsendable.
        json.JSONDecodeError: a tool call's args_json is not valid JSON.
    """
    contents: list[types.Content] = []
    pending_function_responses: list[types.Part] = []
    tool_call_names: dict[str, str] = {}

    def flush_function_responses() -> None:
        if pending_function_responses:
            contents.append(types.Content(role="user", parts=list(pending_function_responses)))
            pending_function_responses.clear()

    for message in messages:
        match message.kind:
            case "tool":
                pending_function_responses.append(
                    _function_response_part(message, tool_call_names)
                )
            case "user":
                flush_function_responses()
                contents.append(types.Content(role="user", parts=_user_parts(message)))
            case "assistant":
                flush_function_responses()
                for tool_call in message.tool_calls:
                    tool_call_names[tool_call.id] = tool_call.name
                contents.append(types.Content(role="model", parts=_assistant_wire_parts(message)))
    flush_function_responses()
    return contents


def _request_contents(messages: Sequence[Message]) -> list[types.Content] | RejectedMessages:
    """Convert messages, or report them unsendable.

    An unsendable Sequence[Message] becomes RejectedMessages. This includes unparseable tool_call.args_json.
    """
    try:
        return _wire_contents(messages)
    except _RejectedMessagesError as rejected:
        return RejectedMessages(error_text=str(rejected))
    except json.JSONDecodeError as not_json:
        return RejectedMessages(
            error_text=f"a tool call's args_json is not valid JSON: {not_json}"
        )


@dataclass(frozen=True, kw_only=True)
class _GeminiRequestParams(RequestParams):
    """One generateContent request: the binding's config and one input's converted contents."""

    model: str
    config: types.GenerateContentConfig
    contents: list[types.Content]

    @override
    def as_json(self) -> str:
        """Render the request as a JSON object, dropping every field left to the provider's default.

        exclude_none omits absent SDK fields.
        http_options is transport configuration, but extra_body enters the request body.
        An unsupported JSON value becomes str(value) so table construction cannot fail on one cell.
        """
        body: dict[str, object] = {
            "model": self.model,
            "contents": [
                content.model_dump(mode="json", exclude_none=True) for content in self.contents
            ],
            "config": self.config.model_dump(
                mode="json", exclude_none=True, exclude={"http_options"}
            ),
        }
        http_options = self.config.http_options
        if isinstance(http_options, types.HttpOptions) and http_options.extra_body:
            body["extra_body"] = http_options.extra_body
        return json.dumps(body, default=str)


def _wire_tool_config(tool_choice: ToolChoice) -> types.ToolConfig:
    """Convert the neutral tool choice.

    Neutral "required" is Gemini mode ANY.
    """
    if isinstance(tool_choice, SpecificToolChoice):
        function_calling_config = types.FunctionCallingConfig(
            mode=types.FunctionCallingConfigMode.ANY,
            allowed_function_names=[tool_choice.tool_name],
        )
    elif isinstance(tool_choice, AllowedToolsChoice):
        function_calling_config = types.FunctionCallingConfig(
            mode=(
                types.FunctionCallingConfigMode.VALIDATED
                if tool_choice.mode == "auto"
                else types.FunctionCallingConfigMode.ANY
            ),
            allowed_function_names=list(tool_choice.tool_names),
        )
    elif tool_choice == "auto":
        function_calling_config = types.FunctionCallingConfig(
            mode=types.FunctionCallingConfigMode.AUTO
        )
    elif tool_choice == "required":
        function_calling_config = types.FunctionCallingConfig(
            mode=types.FunctionCallingConfigMode.ANY
        )
    else:
        function_calling_config = types.FunctionCallingConfig(
            mode=types.FunctionCallingConfigMode.NONE
        )
    return types.ToolConfig(function_calling_config=function_calling_config)


_ADAPTER_POPULATED_TOP_LEVEL_WIRE_KEYS = frozenset({
    "contents",
    "systeminstruction",
    "tools",
    "toolconfig",
    "servicetier",
})
"""The top-level wire-body keys the adapter populates, stored as _normalized_wire_key spells them."""

_ADAPTER_POPULATED_GENERATION_CONFIG_KEYS = frozenset({
    "temperature",
    "maxoutputtokens",
    "responsemimetype",
    "responsejsonschema",
})
"""The generationConfig terminal keys the adapter populates, normalized by _normalized_wire_key.

A binding with `reasoning_level` also populates thinkingConfig.
Unlisted terminal keys such as topK, seed, and stopSequences pass through.
"""


def _normalized_wire_key(key: str) -> str:
    """Normalize a wire-body key the way the SDK matches extra_body keys to wire keys.

    google-genai 3.0.0 _normalize_key_for_matching ignores case and underscores.
    """
    return key.replace("_", "").lower()


def _is_mapping(value: object) -> TypeIs[Mapping[object, object]]:
    return isinstance(value, Mapping)


def _has_only_string_keys(mapping: Mapping[object, object]) -> TypeGuard[Mapping[str, object]]:
    """Report whether every key of `mapping` is a `str`."""
    return all(isinstance(key, str) for key in mapping)


def _is_list(value: object) -> TypeIs[list[object]]:
    return isinstance(value, list)


def _validated_extra_body(
    extra_body: Mapping[str, object], *, reasoning_level: str | None
) -> dict[str, object]:
    """Return the extra body fields the binding can send.

    The SDK recursively merges extra_body into the wire body.
    extra_body wins matched terminal keys.
    _normalized_wire_key compares both mappings.
    Populated top-level keys and generationConfig terminal keys are refused.
    thinkingConfig is refused when `reasoning_level` is set, because the adapter then populates it.
    candidateCount other than 1 or None is refused because the adapter reads one candidate per response.

    Raises:
        ValueError: extra_body has a refused key, or generationConfig has an invalid shape or key.
        ValueError: generationConfig sets candidateCount to a value other than 1 or None.
    """
    reject_extra_body_keys_the_adapter_populates(
        extra_body,
        populated_keys=_ADAPTER_POPULATED_TOP_LEVEL_WIRE_KEYS,
        normalized_key=_normalized_wire_key,
    )
    populated_generation_config_keys = (
        _ADAPTER_POPULATED_GENERATION_CONFIG_KEYS
        if reasoning_level is None
        else _ADAPTER_POPULATED_GENERATION_CONFIG_KEYS | {"thinkingconfig"}
    )
    for key, nested in extra_body.items():
        if _normalized_wire_key(key) != "generationconfig":
            continue
        if not _is_mapping(nested):
            raise ValueError(
                f"extra_body key {key!r} must map to an object: the SDK merge would substitute a non-object value for the generationConfig fields the adapter populates"
            )
        if not _has_only_string_keys(nested):
            raise ValueError(f"extra_body key {key!r} must map to an object with only string keys")
        reject_extra_body_keys_the_adapter_populates(
            nested,
            populated_keys=populated_generation_config_keys,
            normalized_key=_normalized_wire_key,
        )
        if any(
            _normalized_wire_key(key) == "candidatecount" and value not in (None, 1)
            for key, value in nested.items()
        ):
            raise ValueError(
                "generationConfig candidateCount must be 1, None, or absent, because GeminiGenerateContentAdapter reads one candidate per response. "
                "Pass the input once per candidate."
            )
    return dict(extra_body)


def _retry_after_seconds_from_retry_info(details: object) -> float | None:
    """Read the RetryInfo-stated wait from an APIError's details, None on any shape mismatch.

    google-genai 3.0.0 errors.py supplies the error envelope or its inner error dict.
    RetryInfo uses the google/rpc/error_details.proto shape.
    retryDelay is a protobuf Duration encoded as decimal seconds plus "s".
    """
    if not isinstance(details, Mapping):
        return None
    error_body: object = details.get("error", details)
    if not isinstance(error_body, Mapping):
        return None
    entries: object = error_body.get("details")
    if not _is_list(entries):
        return None
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        type_url: object = entry.get("@type", "")
        if not (isinstance(type_url, str) and type_url.endswith("RetryInfo")):
            continue
        delay: object = entry.get("retryDelay")
        if not isinstance(delay, str) or not delay.endswith("s"):
            return None
        try:
            retry_after_seconds = float(delay[:-1])
        except ValueError:
            return None
        return retry_after_seconds if retry_after_seconds > 0 else None
    return None


def _retry_after_seconds_from_error(failure: errors.APIError) -> float | None:
    """Read the server-stated wait: response headers first, then the body's RetryInfo detail."""
    if failure.response is not None:
        header_stated = retry_after_seconds_from_headers(failure.response.headers)
        if header_stated is not None:
            return header_stated
    return _retry_after_seconds_from_retry_info(failure.details)


def _sdk_retries(error: Exception) -> bool:
    """Return whether the google-genai retry predicate for default `HttpRetryOptions` retries `error`.

    google-genai types the `retry_args` result as `dict[str, Any]`.
    Its "retry" entry is a tenacity `retry_if_exception`, whose `predicate` takes an exception and returns a bool.
    """
    predicate: Callable[[BaseException], bool] = _api_client.retry_args(types.HttpRetryOptions())[
        "retry"
    ].predicate
    return predicate(error)


def gemini_request_failure(error: Exception) -> RequestFailure:
    """Return the `RequestFailure` using the SDK retry predicate and the provider's quota pause rule.

    google-genai 3.0.0 retries statuses 408, 429, 500, 502, 503, and 504.
    Its predicate also retries httpx2 timeouts and connection failures.
    Statuses 429 and 503 pause the quota.
    Other failures pause nothing.
    The predicate uses default `HttpRetryOptions`, so retry options configured on the caller's client do not apply.
    Response headers take precedence over body `RetryInfo` for the server-stated wait.
    The SDK reads neither on generateContent.
    `request_failure_from_response` names each `APIError` failure.
    An `APIError` without a code, other exceptions, and failed SDK retry decisions are `unknown_exception`.
    google-genai 3.0.0 reads a missing code from the response body, so `code` may be None.
    """
    retries = sdk_retry_decision(lambda: _sdk_retries(error))
    if isinstance(retries, RequestFailure):
        return retries
    if not isinstance(error, errors.APIError) or error.code is None:
        return RequestFailure(
            kind="transient" if retries else "unknown_exception",
            pauses_quota=False,
            retry_after_seconds=None,
        )
    return request_failure_from_response(
        status_code=error.code,
        retry_after_seconds=_retry_after_seconds_from_error(error),
        retries=retries,
        pauses_quota=error.code in _PAUSE_STATUSES,
    )


class GeminiGenerateContentAdapter(Adapter):
    """Adapter over a genai.Client, reaching the Gemini Developer API or Vertex AI.

    client.vertexai selects the platform, so __init__ validates provider_name.
    """

    def __init__(
        self,
        *,
        client: genai.Client,
        model: str,
        pricing: GeminiPricingTable,
        provider_name: str,
        service_tier: GeminiServiceTier | None = None,
    ) -> None:
        """Store the SDK client and request pricing without sending a request.

        `client` must use the SDK's default httpx2 HTTP client, because langchaint supports no other.
        `provider_name` records the provider reached by `client`.
        A Vertex AI client requires `"gcp.vertex_ai"`.
        At bind time, `extra_body=None` captures the client's HTTP `extra_body`.
        An explicit mapping replaces the client's `extra_body`, including an empty mapping.
        Per-request options disable retries without copying the client.
        `pricing` prices each reported `traffic_type`.
        `service_tier` requests a tier, while reported `traffic_type` selects pricing.

        Raises:
            ValueError: A Vertex client uses another `provider_name`.
        """
        if client.vertexai and provider_name != _VERTEX_PROVIDER_NAME:
            raise ValueError(
                f"provider_name={provider_name!r} contradicts client.vertexai=True; use provider_name={_VERTEX_PROVIDER_NAME!r} for Vertex AI"
            )
        super().__init__(
            client=client,
            model=model,
            provider_name=provider_name,
            automatic_cache_breakpoints_default=False,
        )
        self.client: genai.Client = client
        self.pricing: GeminiPricingTable = pricing
        self.service_tier: GeminiServiceTier | None = service_tier

    def _bind(
        self, binding: Binding, *, response_json_schema: dict[str, object] | None
    ) -> BoundAdapter:
        """Prepare the Gemini configuration shared by every input.

        Disabling automatic continuation and automatic function calling keeps the SDK from sending follow-up requests
        or warning when function declarations accompany provider-executed tools.
        google-genai 3.6.1 enables automatic continuation and automatic function calling by default.
        Structured configs send `response_json_schema` with `response_mime_type="application/json"`.
        Caches selected through `extra_body["cachedContent"]` must not declare tools.
        Bound tools determine output types.

        Raises:
            TypeError: A provider value does not support copying.
            pydantic.ValidationError: A provider-executed tool fails `types.Tool` validation.
            ValueError: Parallel calls are disabled, `system_prompt` is empty, or a key is reserved.
            ValueError: `extra_body` sets `generationConfig.candidateCount` to a value other than 1 or `None`.
            ValueError: Provider-executed tools use a choice other than "auto",
                a model that is not Gemini 3 or newer, or Vertex AI.
            ValueError: A bound charged tool has no stated price.
        """
        binding = binding.snapshot()
        extra_body = binding.extra_body
        if extra_body is None:
            # google-genai 3.6.1 exposes client HTTP options only on `_api_client._http_options`.
            extra_body = deepcopy(self.client._api_client._http_options.extra_body or {})  # pyrefly: ignore[protected-access]
        if not binding.parallel_tool_calls:
            raise ValueError(
                "Gemini generateContent cannot disable parallel function calls with parallel_tool_calls=False"
            )
        if binding.provider_executed_tools and binding.tool_choice != "auto":
            raise ValueError(
                "Gemini provider_executed_tools require tool_choice='auto'. "
                "Gemini ToolConfig selects function declarations only."
            )
        if binding.provider_executed_tools and self.provider_name == _VERTEX_PROVIDER_NAME:
            raise ValueError("Gemini provider_executed_tools require the Gemini Developer API")
        normalized_provider_executed_tools, provider_executed_tool_fields = (
            _normalize_provider_executed_tools(binding.provider_executed_tools)
        )
        _require_provider_executed_tool_support(
            model=self.model,
            pricing=self.pricing,
            provider_executed_tool_fields=provider_executed_tool_fields,
        )
        system_instruction: str | types.Content | None = None
        if binding.system_prompt is not None:
            if isinstance(binding.system_prompt, str):
                system_instruction = binding.system_prompt
            else:
                if not binding.system_prompt:
                    raise ValueError("system_prompt must contain at least one TextPart")
                system_instruction = types.Content(
                    parts=[types.Part(text=part.text) for part in binding.system_prompt]
                )
        tools: list[types.Tool] | None = None
        tool_config: types.ToolConfig | None = None
        if binding.tool_schemas:
            tools = [
                types.Tool(
                    function_declarations=[
                        types.FunctionDeclaration(
                            name=tool_schema.name,
                            description=tool_schema.description,
                            parameters_json_schema=dict(tool_schema.args_schema),
                        )
                        for tool_schema in binding.tool_schemas
                    ]
                )
            ]
        if binding.provider_executed_tools:
            if tools is None:
                tools = []
            tools.extend(normalized_provider_executed_tools)
            tool_config = types.ToolConfig(
                function_calling_config=(
                    types.FunctionCallingConfig(mode=types.FunctionCallingConfigMode.VALIDATED)
                    if binding.tool_schemas
                    else None
                ),
                include_server_side_tool_invocations=True,
            )
        elif binding.tool_schemas:
            tool_config = _wire_tool_config(binding.tool_choice)
        thinking_config: types.ThinkingConfig | None = None
        if binding.reasoning_level is not None:
            thinking_level = types.ThinkingLevel(binding.reasoning_level)
            if thinking_level.value != binding.reasoning_level:
                raise ValueError(
                    f"reasoning_level {binding.reasoning_level!r} is not an exact Gemini value; the Gemini SDK normalizes it to {thinking_level.value!r}"
                )
            thinking_config = types.ThinkingConfig(
                thinking_level=thinking_level,
                include_thoughts=True,
            )
        return _BoundGemini(
            adapter=self,
            config=types.GenerateContentConfig(
                http_options=types.HttpOptions(
                    retry_options=types.HttpRetryOptions(attempts=1),
                    extra_body=_validated_extra_body(
                        extra_body, reasoning_level=binding.reasoning_level
                    ),
                ),
                automatic_continuation=False,
                automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                system_instruction=system_instruction,
                tools=tools,
                tool_config=tool_config,
                temperature=binding.temperature,
                max_output_tokens=binding.max_completion_tokens,
                thinking_config=thinking_config,
                service_tier=(
                    types.ServiceTier(self.service_tier) if self.service_tier is not None else None
                ),
                response_mime_type="application/json"
                if response_json_schema is not None
                else None,
                response_json_schema=response_json_schema,
            ),
            provider_executed_tool_fields=provider_executed_tool_fields,
        )

    @override
    def bind_text(self, binding: Binding) -> BoundAdapter:
        """Bind for plain-text output without I/O.

        Raises:
            TypeError: A provider value does not support copying.
            pydantic.ValidationError: A provider-executed tool is invalid.
            ValueError: `binding` contains unsupported values.
        """
        return self._bind(binding, response_json_schema=None)

    @override
    def bind_structured(self, binding: Binding, response_format: type[BaseModel]) -> BoundAdapter:
        """Bind for structured output in response_format without I/O.

        google-genai 3.0.0 parses concatenated non-thought text, and langchaint validates only the final text part.
        Source: https://github.com/googleapis/python-genai/blob/v3.0.0/google/genai/types.py

        Raises:
            TypeError: A provider value does not support copying.
            pydantic.ValidationError: A provider-executed tool is invalid.
            ValueError: `binding` contains unsupported values.
            pydantic.PydanticInvalidForJsonSchema: `response_format` cannot produce a JSON schema.
            pydantic.PydanticUserError: `response_format` is not fully defined.
        """
        return self._bind(
            binding,
            response_json_schema=without_schema_titles(TypeAdapter(response_format).json_schema()),
        )

    @override
    def request_failure(self, error: Exception) -> RequestFailure:
        """Delegate to gemini_request_failure.

        A mid-stream error chunk raises `APIError`, as an error status does.
        """
        return gemini_request_failure(error)


def _has_populated_value(value: object) -> bool:
    """Return whether `value` contains any value other than `None`, empty lists, empty mappings, or empty models."""
    if isinstance(value, BaseModel):
        return any(_has_populated_value(field_value) for _, field_value in value)
    if _is_list(value):
        return any(_has_populated_value(item) for item in value)
    if _is_mapping(value):
        return any(_has_populated_value(item) for item in value.values())
    return value is not None


def _prefer_populated[T](current: T | None, incoming: T | None) -> T | None:
    """Return `incoming` when non-None and either `current` is absent or `incoming` is populated."""
    if incoming is not None and (current is None or _has_populated_value(incoming)):
        return incoming
    return current


def _merge_metadata_model[ModelT: BaseModel](
    current: ModelT | None, incoming: ModelT | None
) -> ModelT | None:
    """Merge populated fields from `incoming` onto `current`, preserving earlier fields."""
    if incoming is None:
        return current
    if current is None:
        return incoming
    updates: dict[str, object] = {}
    for (field_name, current_value), (_, incoming_value) in zip(current, incoming, strict=True):
        if not _has_populated_value(incoming_value):
            continue
        if (
            isinstance(current_value, BaseModel)
            and isinstance(incoming_value, BaseModel)
            and type(current_value) is type(incoming_value)
        ):
            current_model: BaseModel = current_value
            incoming_model: BaseModel = incoming_value
            updates[field_name] = _merge_metadata_model(current_model, incoming_model)
        else:
            updates[field_name] = incoming_value
    return current.model_copy(update=updates) if updates else current


class _ResponseAccumulator:
    """Assemble streamed chunks into one GenerateContentResponse.

    `assembled_response` uses this class.

    _GeminiStream reads the public accumulated values before response() is built.
    """

    def __init__(self) -> None:
        self.parts: list[types.Part] = []
        self.finish_reason: types.FinishReason | None = None
        self.finish_message: str | None = None
        self.usage_metadata: types.GenerateContentResponseUsageMetadata | None = None
        self.model_version: str | None = None
        self.response_id: str | None = None
        self.prompt_feedback: types.GenerateContentResponsePromptFeedback | None = None
        self.grounding_metadata: types.GroundingMetadata | None = None
        self.url_context_metadata: types.UrlContextMetadata | None = None
        self.citation_metadata: types.CitationMetadata | None = None
        self.safety_ratings: list[types.SafetyRating] | None = None
        self.continuation_token: bytes | None = None

    def add(self, chunk: types.GenerateContentResponse) -> list[int]:
        """Fold one chunk in: scalars take the last non-None value, and parts append or merge.

        Candidate metadata models merge populated fields across chunks, and safety ratings take the last populated list.
        Only the first part can continue the last accumulated part.
        Continuation requires text parts with equal thought values and no prior thought_signature.
        Their text concatenates, and the incoming thought_signature ends the merged part.

        Returns:
            The `parts` index of the assembled part that holds each part of the chunk's first candidate.
        """
        if chunk.usage_metadata is not None:
            self.usage_metadata = chunk.usage_metadata
        if chunk.model_version is not None:
            self.model_version = chunk.model_version
        if chunk.response_id is not None:
            self.response_id = chunk.response_id
        if chunk.prompt_feedback is not None:
            self.prompt_feedback = chunk.prompt_feedback
        candidates = chunk.candidates
        if not candidates:
            return []
        candidate = candidates[0]
        if candidate.finish_reason is not None:
            self.finish_reason = candidate.finish_reason
        if candidate.finish_message is not None:
            self.finish_message = candidate.finish_message
        self.grounding_metadata = _merge_metadata_model(
            self.grounding_metadata, candidate.grounding_metadata
        )
        self.url_context_metadata = _merge_metadata_model(
            self.url_context_metadata, candidate.url_context_metadata
        )
        self.citation_metadata = _merge_metadata_model(
            self.citation_metadata, candidate.citation_metadata
        )
        self.safety_ratings = _prefer_populated(self.safety_ratings, candidate.safety_ratings)
        if candidate.continuation_token is not None:
            self.continuation_token = candidate.continuation_token
        assembled_indices: list[int] = []
        for index, part in enumerate(_candidate_parts(chunk)):
            last = self.parts[-1] if self.parts else None
            if index == 0 and last is not None and _continues_text(last, part):
                self.parts[-1] = last.model_copy(
                    update={
                        "text": (last.text or "") + (part.text or ""),
                        "thought_signature": part.thought_signature,
                    }
                )
            else:
                self.parts.append(part)
            assembled_indices.append(len(self.parts) - 1)
        return assembled_indices

    def blocked(self) -> bool:
        """Whether a prompt_feedback with a block_reason arrived, which ends a stream without candidates."""
        return self.prompt_feedback is not None and self.prompt_feedback.block_reason is not None

    def response(self) -> types.GenerateContentResponse:
        """Build the assembled response."""
        candidates: list[types.Candidate] | None = None
        if self.parts or self.finish_reason is not None:
            candidates = [
                types.Candidate(
                    content=(
                        types.Content(role="model", parts=list(self.parts)) if self.parts else None
                    ),
                    finish_reason=self.finish_reason,
                    finish_message=self.finish_message,
                    grounding_metadata=self.grounding_metadata,
                    url_context_metadata=self.url_context_metadata,
                    citation_metadata=self.citation_metadata,
                    safety_ratings=self.safety_ratings,
                    continuation_token=self.continuation_token,
                )
            ]
        return types.GenerateContentResponse(
            candidates=candidates,
            prompt_feedback=self.prompt_feedback,
            usage_metadata=self.usage_metadata,
            model_version=self.model_version,
            response_id=self.response_id,
        )


def _continues_text(last: types.Part, incoming: types.Part) -> bool:
    """Whether incoming is the next slice of last: both text, same thought flag, last unsigned."""
    return (
        last.text is not None
        and incoming.text is not None
        and bool(last.thought) == bool(incoming.thought)
        and last.thought_signature is None
    )


def _candidate_parts(response: types.GenerateContentResponse) -> list[types.Part]:
    """Read the first candidate's parts, empty wherever the walk finds None."""
    candidates = response.candidates
    if not candidates:
        return []
    content = candidates[0].content
    if content is None or content.parts is None:
        return []
    return content.parts


def assembled_response(
    chunks: Iterable[types.GenerateContentResponse],
) -> types.GenerateContentResponse:
    """Assemble streamed chunks into one `GenerateContentResponse`.

    _ResponseAccumulator.add defines the merge rule.
    Adapter conformance tests compare the assembled response with a non-streamed one.
    """
    accumulator = _ResponseAccumulator()
    for chunk in chunks:
        _ = accumulator.add(chunk)
    return accumulator.response()


class _GeminiStream(AdapterStream):
    """One open generateContent stream, wrapping the SDK's chunk iterator."""

    def __init__(
        self,
        *,
        chunks: AsyncIterator[types.GenerateContentResponse],
        pricing: GeminiPricingTable,
        provider_executed_tool_fields: frozenset[str] = frozenset(),
        first_chunk: types.GenerateContentResponse | None = None,
    ) -> None:
        """`first_chunk` precedes `chunks`.

        `None` means `open_stream` pulled no chunk.
        """
        self._chunks = chunks
        self._pricing = pricing
        self._provider_executed_tool_fields = provider_executed_tool_fields
        self._first_chunk = first_chunk
        self._accumulator = _ResponseAccumulator()
        self._billing_complete = False

    async def _first_then_rest(self) -> AsyncIterator[types.GenerateContentResponse]:
        """Chain the pulled-ahead first_chunk onto the SDK iterator.

        Yields:
            first_chunk when one was pulled ahead, then every chunk of the SDK iterator.
        """
        if self._first_chunk is not None:
            yield self._first_chunk
        async for chunk in self._chunks:
            yield chunk

    @override
    async def items(self) -> AsyncIterator[StreamItem]:
        """Translate chunks into answer text, reasoning deltas, and complete tool calls.

        Yields:
            Each function call arrives whole and yields no `ToolCallDelta`.
            `REASONING_PART_SEPARATOR` separates text from different assembled reasoning parts.
            `_ResponseAccumulator.add` defines which wire parts merge into one assembled part.

        Raises:
            StreamProtocolError: The stream ends without `finish_reason` or `block_reason`.
            errors.APIError: The SDK iterator receives a mid-stream error.
        """
        last_reasoning_index: int | None = None
        async for chunk in self._first_then_rest():
            assembled_indices = self._accumulator.add(chunk)
            for part, assembled_index in zip(
                _candidate_parts(chunk), assembled_indices, strict=True
            ):
                if part.function_call is not None:
                    yield _tool_call_from(part.function_call)
                if part.text:
                    if part.thought:
                        if last_reasoning_index not in (None, assembled_index):
                            yield ReasoningDelta(text=REASONING_PART_SEPARATOR)
                        last_reasoning_index = assembled_index
                        yield ReasoningDelta(text=part.text)
                    else:
                        yield part.text
        if self._accumulator.finish_reason is None and not self._accumulator.blocked():
            raise StreamProtocolError("stream ended without a finish reason or a block reason")
        self._billing_complete = True

    @override
    async def final(self) -> types.GenerateContentResponse:
        """Return the response assembled from the stream's chunks, after the stream ends."""
        return self._accumulator.response()

    @override
    def provider_billing(self) -> ProviderBilling | None:
        """Return available billing from accumulated stream evidence.

        Return `None` until usage metadata arrives unless a charged provider-executed tool is configured.
        Return NaN for the provider-executed tool cost while billing is incomplete and a charged tool is configured.
        """
        charged_fields = (
            self._provider_executed_tool_fields & _CHARGED_PROVIDER_EXECUTED_TOOL_FIELDS
        )
        if self._accumulator.usage_metadata is None and not charged_fields:
            return None
        return _billing_from_provider_evidence(
            self._accumulator.usage_metadata,
            _provider_executed_tool_calls(self._accumulator.parts),
            self._pricing,
            provider_executed_tool_fields=self._provider_executed_tool_fields,
            billing_complete=self._billing_complete,
        )

    @override
    def request_id(self) -> str | None:
        """Return None: google-genai 3.0.0 names no request-id header.

        Each streamed chunk carries the response headers as `sdk_http_response.headers`, a `dict[str, str]`.
        """
        return None

    @override
    async def close(self) -> None:
        """Close the SDK's chunk iterator.

        An async generator's aclose is idempotent.

        A test iterator without aclose has no connection to close.
        """
        if isinstance(self._chunks, AsyncGenerator):
            await self._chunks.aclose()


def _as_response(raw: BaseModel) -> types.GenerateContentResponse:
    """BoundAdapter accepts BaseModel because the neutral core imports no SDK.

    This adapter produces GenerateContentResponse.

    Raises:
        TypeError: raw is not a genai GenerateContentResponse.
    """
    if not isinstance(raw, types.GenerateContentResponse):
        raise TypeError(f"expected a genai GenerateContentResponse, got {type(raw).__name__}")
    return raw


def _normalized_stop_reason(
    finish_reason: types.FinishReason, assistant_message: AssistantMessage
) -> StopReason:
    """Map the finish reason to the neutral vocabulary."""
    if finish_reason == types.FinishReason.MAX_TOKENS:
        return "max_completion_tokens"
    if finish_reason in _REFUSAL_FINISH_REASONS:
        return "refusal"
    if finish_reason == types.FinishReason.STOP:
        return "tool_call" if assistant_message.tool_calls else "stop"
    return "other"


def _cannot_continue(finish_reason: types.FinishReason) -> str | None:
    """Return the error text for a finish reason outside `_FINISHED_FINISH_REASONS`, or `None` for any other."""
    if finish_reason in _FINISHED_FINISH_REASONS:
        return None
    return (
        f"gemini returned finish_reason {finish_reason.value!r}, which langchaint cannot continue"
    )


class _BoundGemini(BoundAdapter):
    """A Gemini adapter bound to a frozen prefix."""

    def __init__(
        self,
        *,
        adapter: GeminiGenerateContentAdapter,
        config: types.GenerateContentConfig,
        provider_executed_tool_fields: frozenset[str],
    ) -> None:
        self._adapter = adapter
        self._client = adapter.client
        self._model = adapter.model
        self._config = config
        self._provider_executed_tool_fields = provider_executed_tool_fields

    @override
    def config_fingerprint_data(self) -> Mapping[str, object]:
        """Return the model URL parameters and the JSON body fields shared by every input.

        Uses google-genai 3.6.1 internal `_GenerateContentParameters` converters and `_common` helpers.

        Raises:
            TypeError: The SDK cannot prepare the bound model or configuration.
        """
        parameters = types._GenerateContentParameters(model=self._model, config=self._config)
        convert = (
            models._GenerateContentParameters_to_vertex
            if self._client.vertexai
            else models._GenerateContentParameters_to_mldev
        )
        api_client = self._client._api_client  # pyrefly: ignore[protected-access]
        try:
            body = _common.encode_unserializable_types(
                _common.convert_to_dict(convert(api_client, parameters, None, parameters))
            )
        except ValueError as error:
            raise TypeError(f"Gemini cannot prepare the bound request: {error}") from error
        model_url_params = body.pop("_url")
        http_options = self._config.http_options
        assert http_options is not None
        assert http_options.extra_body is not None
        _common.recursive_dict_update(body, http_options.extra_body)
        return {"model_url_params": model_url_params, "body": body}

    @override
    def billing_from_raw(self, raw: BaseModel) -> ProviderBilling:
        """Price the response's counters at the rates its reported traffic_type selects.

        Raises:
            TypeError: raw is not a genai GenerateContentResponse.
            pydantic.ValidationError: the response's counters leave a category negative.
        """
        return _billing_from_response(
            _as_response(raw),
            self._adapter.pricing,
            provider_executed_tool_fields=self._provider_executed_tool_fields,
        )

    @override
    def identity_from_raw(self, raw: BaseModel, *, request_id: str | None) -> ResponseIdentity:
        """Combine the response's id and model with request_id.

        Both fields are optional on the SDK response.
        An absent field reports as the empty string.

        Raises:
            TypeError: raw is not a genai GenerateContentResponse.
        """
        response = _as_response(raw)
        return ResponseIdentity(
            model_served=response.model_version or "",
            response_id=response.response_id or "",
            request_id=request_id,
        )

    @override
    def build_request_params(
        self, messages: Sequence[Message]
    ) -> RequestParams | RejectedMessages:
        """Pair the input's contents with the bound config."""
        contents = _request_contents(messages)
        if isinstance(contents, RejectedMessages):
            return contents
        return _GeminiRequestParams(model=self._model, config=self._config, contents=contents)

    @override
    async def open_stream(
        self, request_params: RequestParams, *, request_count: int
    ) -> AdapterStream:
        """Open one generate_content_stream and return the live stream.

        In google-genai 3.0.0, awaiting generate_content_stream returns an unstarted async generator.
        Pulling first_chunk performs connection I/O before any event is yielded.
        _GeminiStream yields first_chunk first.

        Raises:
            TypeError: request was built by another adapter.
            Exception: The SDK fails to open the stream.
        """
        params = narrowed_request_params(request_params, _GeminiRequestParams)
        chunks = await self._client.aio.models.generate_content_stream(
            model=params.model, contents=params.contents, config=params.config
        )
        try:
            first_chunk = await anext(chunks)
        except StopAsyncIteration:
            first_chunk = None
        return _GeminiStream(
            chunks=chunks,
            pricing=self._adapter.pricing,
            provider_executed_tool_fields=self._provider_executed_tool_fields,
            first_chunk=first_chunk,
        )

    @override
    def interpret(self, raw: BaseModel) -> FinishedResponse | Refusal:
        """Read the first candidate, or a blocked prompt as `Refusal`.

        The stream that assembled `raw` finished, so a finish_reason or a block_reason arrived.
        A response without candidates received neither parts nor a finish_reason, so its prompt was blocked.
        It becomes Refusal with an assistant message without parts.

        Raises:
            TypeError: raw is not a genai GenerateContentResponse.
        """
        candidates = _as_response(raw).candidates
        if not candidates:
            return Refusal(assistant_message=AssistantMessage(content=()))
        candidate = candidates[0]
        # Gemini returns no candidates for a blocked prompt, so a stream with a candidate ended with a finish_reason.
        # Source: https://aistudio.google.com/api-reference/generate-content, read 2026-11-02.
        finish_reason = candidate.finish_reason
        assert finish_reason is not None
        assistant_message = _assistant_message_from(candidate.content)
        return FinishedResponse(
            assistant_message=assistant_message,
            stop_reason=_normalized_stop_reason(finish_reason, assistant_message),
            cannot_continue=_cannot_continue(finish_reason),
        )
