"""Test Gemini generateContent with constructed SDK objects.

Tests cover Usage, stop reasons, reasoning, tool calls, streams, and errors.
"""

import json
import logging
import math
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import replace
from typing import NamedTuple, override

import httpx2
import pytest
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, JsonValue, TypeAdapter

from langchaint import (
    AllowedToolsChoice,
    AssistantMessage,
    AssistantPart,
    AudioPart,
    Billing,
    ContentPart,
    ImagePart,
    ImageUrlPart,
    LongContextPricing,
    Message,
    ReasoningDelta,
    ReasoningPart,
    SpecificToolChoice,
    StopReason,
    StreamItem,
    TextPart,
    ToolCall,
    ToolMessage,
    UserMessage,
    llm_from_adapter,
    without_schema_titles,
)
from langchaint.adapter import (
    REASONING_PART_SEPARATOR,
    UNPRICED_TOKEN_RATES,
    Adapter,
    AdapterStream,
    Binding,
    BoundAdapter,
    ProviderBilling,
    Refusal,
    RejectedMessages,
    RequestFailure,
    RequestParams,
    ToolChoice,
)
from langchaint.conformance import PartWireConformance
from langchaint.gemini import (
    GeminiGenerateContentAdapter,
    GeminiPricingTable,
    GeminiRates,
    GeminiServiceTier,
    assembled_response,
)
from langchaint.gemini.generate_content_adapter import (
    _billing_from_response as _provider_billing_from_response,
)
from langchaint.gemini.generate_content_adapter import (
    _billing_from_usage as _provider_billing_from_usage,
)
from langchaint.gemini.generate_content_adapter import (
    _GeminiRequestParams,
    _GeminiStream,
    _sdk_retries,
)
from langchaint.tools import ToolSchema
from tests.helpers import finished_response, run_with_timeout, terminal, with_sdk_retry_decisions


def _billing_from_usage(
    usage_metadata: types.GenerateContentResponseUsageMetadata | None,
    pricing: GeminiPricingTable,
    *,
    provider_executed_tool_cost_in_usd: float,
) -> Billing:
    return _provider_billing_from_usage(
        usage_metadata,
        pricing,
        provider_executed_tool_cost_in_usd=provider_executed_tool_cost_in_usd,
    ).billing


def _billing_from_response(
    response: types.GenerateContentResponse,
    pricing: GeminiPricingTable,
    *,
    provider_executed_tool_fields: frozenset[str] = frozenset(),
    billing_complete: bool = True,
) -> Billing:
    return _provider_billing_from_response(
        response,
        pricing,
        provider_executed_tool_fields=provider_executed_tool_fields,
        billing_complete=billing_complete,
    ).billing


_ON_DEMAND_RATES = GeminiRates(
    input_tokens_cache_none=1.0,
    input_tokens_cache_read=0.1,
    output_tokens=10.0,
)

_PRICING = GeminiPricingTable(
    on_demand=_ON_DEMAND_RATES,
    google_search_usd_per_query=0.014,
    google_maps_usd_per_query=0.014,
)
"""The on-demand tier alone, so a response reporting another traffic_type prices its tokens at NaN."""

_LONG_PROMPT_TABLE = GeminiPricingTable(
    on_demand=_ON_DEMAND_RATES,
    google_search_usd_per_query=0.014,
    google_maps_usd_per_query=0.014,
    long_context=LongContextPricing(
        prompt_tokens_above=200, input_multiplier=2.0, output_multiplier=1.5
    ),
)
"""Long input rates are twice the base rates, and the long output rate is 1.5 times the base.

The unequal multipliers let a test detect swapped multipliers.
"""

_OFFLINE_CLIENT = genai.Client(api_key="offline", vertexai=False)
"""Reuse this client by default to avoid repeated client construction."""


def _adapter(
    *,
    client: genai.Client = _OFFLINE_CLIENT,
    model: str = "gemini-3.5-flash",
    pricing: GeminiPricingTable = _PRICING,
    provider_name: str = "gcp.gemini",
    service_tier: GeminiServiceTier | None = None,
) -> GeminiGenerateContentAdapter:
    """Build the adapter under test, offline unless client says otherwise."""
    return GeminiGenerateContentAdapter(
        client=client,
        model=model,
        pricing=pricing,
        provider_name=provider_name,
        service_tier=service_tier,
    )


def _binding(
    *,
    system_prompt: str | tuple[TextPart, ...] | None = None,
    tool_schemas: tuple[ToolSchema, ...] = (),
    provider_executed_tools: tuple[Mapping[str, object], ...] = (),
    tool_choice: ToolChoice = "auto",
    parallel_tool_calls: bool = True,
    max_completion_tokens: int | None = None,
    reasoning_level: str | None = None,
    temperature: float | None = None,
    automatic_cache_breakpoints: bool = False,
    extra_body: Mapping[str, object] | None = None,
) -> Binding:
    return Binding(
        system_prompt=system_prompt,
        tool_schemas=tool_schemas,
        provider_executed_tools=provider_executed_tools,
        tool_choice=tool_choice,
        parallel_tool_calls=parallel_tool_calls,
        max_completion_tokens=max_completion_tokens,
        reasoning_level=reasoning_level,
        temperature=temperature,
        automatic_cache_breakpoints=automatic_cache_breakpoints,
        extra_body=extra_body,
    )


def _request_config(
    binding: Binding, adapter: GeminiGenerateContentAdapter | None = None
) -> types.GenerateContentConfig:
    bound_adapter = (adapter if adapter is not None else _adapter()).bind_text(binding)
    request = bound_adapter.build_request_params([UserMessage(content="hi")])
    assert isinstance(request, _GeminiRequestParams)
    return request.config


def _built_request(
    messages: Sequence[Message], binding: Binding | None = None
) -> _GeminiRequestParams:
    """Build a request that must be valid."""
    request = (
        _adapter()
        .bind_text(binding if binding is not None else _binding())
        .build_request_params(messages)
    )
    assert isinstance(request, _GeminiRequestParams)
    return request


def _usage_metadata(
    *,
    prompt_token_count: int = 100,
    cached_content_token_count: int | None = 40,
    tool_use_prompt_token_count: int | None = 20,
    candidates_token_count: int | None = 50,
    thoughts_token_count: int | None = 10,
    traffic_type: types.TrafficType | None = None,
) -> types.GenerateContentResponseUsageMetadata:
    """Populate every token counter read by `_billing_from_usage` by default."""
    return types.GenerateContentResponseUsageMetadata(
        prompt_token_count=prompt_token_count,
        cached_content_token_count=cached_content_token_count,
        tool_use_prompt_token_count=tool_use_prompt_token_count,
        candidates_token_count=candidates_token_count,
        thoughts_token_count=thoughts_token_count,
        traffic_type=traffic_type,
    )


def _response(
    parts: Sequence[types.Part] | None,
    *,
    finish_reason: types.FinishReason | None = types.FinishReason.STOP,
    usage_metadata: types.GenerateContentResponseUsageMetadata | None = None,
    grounding_metadata: types.GroundingMetadata | None = None,
    block_reason: types.BlockedReason | None = None,
) -> types.GenerateContentResponse:
    """`parts=None` and `finish_reason=None` produce a response without candidates."""
    candidates: list[types.Candidate] | None = None
    if parts is not None or finish_reason is not None:
        candidates = [
            types.Candidate(
                content=(
                    types.Content(role="model", parts=list(parts)) if parts is not None else None
                ),
                finish_reason=finish_reason,
                grounding_metadata=grounding_metadata,
            )
        ]
    return types.GenerateContentResponse(
        candidates=candidates,
        prompt_feedback=(
            types.GenerateContentResponsePromptFeedback(block_reason=block_reason)
            if block_reason is not None
            else None
        ),
        usage_metadata=usage_metadata,
        model_version="gemini-3.5-flash",
        response_id="resp-1",
    )


def _provider_call_parts(
    *,
    tool_call_id: str,
    tool_type: types.ToolType,
    queries: object,
) -> list[types.Part]:
    """Build one server-side tool call and its response."""
    return [
        types.Part(
            tool_call=types.ToolCall(
                id=tool_call_id,
                tool_type=tool_type,
                args={"queries": queries},
            )
        ),
        types.Part(
            tool_response=types.ToolResponse(
                id=tool_call_id,
                tool_type=tool_type,
                response={},
            )
        ),
    ]


def _gemini_stream(chunks: Sequence[types.GenerateContentResponse]) -> _GeminiStream:

    async def chunk_iterator() -> AsyncIterator[types.GenerateContentResponse]:
        for chunk in chunks:
            yield chunk

    return _GeminiStream(chunks=chunk_iterator(), pricing=_PRICING)


def _drained(stream: AdapterStream) -> list[StreamItem]:

    async def drain() -> list[StreamItem]:
        return [item async for item in stream.items()]

    return run_with_timeout(drain())


def _api_error(
    code: int,
    *,
    headers: Mapping[str, str] | None = None,
    retry_delay: str | None = None,
) -> errors.APIError:
    """Build an `APIError` with an `{"error": ...}` body, matching the HTTP error path in google-genai 3.0.0."""
    details: list[dict[str, object]] = []
    if retry_delay is not None:
        details.append({
            "@type": "type.googleapis.com/google.rpc.RetryInfo",
            "retryDelay": retry_delay,
        })
    body = {
        "error": {"code": code, "message": "provider text", "status": "STATUS", "details": details}
    }
    response = httpx2.Response(code, headers=dict(headers)) if headers is not None else None
    return errors.APIError(code, body, response)


class _Answer(BaseModel):
    value: int


# --- bind ---


_NO_SDK_RETRIES = types.HttpOptions(
    retry_options=types.HttpRetryOptions(attempts=1), extra_body={}
)
"""The http_options every binding sends, so max_requests counts every request."""

_NO_SDK_AFC = types.AutomaticFunctionCallingConfig(disable=True)
"""The automatic_function_calling config every binding sends, so the SDK runs no tool loop or AFC warning."""


def _echo_schema() -> ToolSchema:
    return ToolSchema(
        name="echo",
        description="Echo the city back.",
        args_schema={"type": "object", "properties": {"city": {"type": "string"}}},
    )


_ECHO_DECLARATION = types.FunctionDeclaration(
    name="echo",
    description="Echo the city back.",
    parameters_json_schema={"type": "object", "properties": {"city": {"type": "string"}}},
)

_SUPPORTED_PROVIDER_EXECUTED_TOOLS: tuple[Mapping[str, object], ...] = (
    {"code_execution": {}},
    {"file_search": {"file_search_store_names": ["fileSearchStores/one"]}},
    {"google_maps": {}},
    {"google_search": {}},
    {"url_context": {}},
    {"google_search": {}, "google_maps": {}},
)
"""Each reviewed Gemini provider field, and one mapping populating two of them."""


class _ConfigCase(NamedTuple):
    case_id: str
    binding: Binding
    config: types.GenerateContentConfig


_CONFIG_CASES = [
    _ConfigCase(
        "unset_fields_send_nothing",
        _binding(),
        types.GenerateContentConfig(
            automatic_continuation=False,
            automatic_function_calling=_NO_SDK_AFC,
            http_options=_NO_SDK_RETRIES,
        ),
    ),
    # Implicit caching has no wire form, so the parameter changes nothing.
    _ConfigCase(
        "automatic_cache_breakpoints_has_no_wire_form",
        _binding(automatic_cache_breakpoints=True),
        types.GenerateContentConfig(
            automatic_continuation=False,
            automatic_function_calling=_NO_SDK_AFC,
            http_options=_NO_SDK_RETRIES,
        ),
    ),
    _ConfigCase(
        "system_prompt_text",
        _binding(system_prompt="be terse"),
        types.GenerateContentConfig(
            automatic_continuation=False,
            automatic_function_calling=_NO_SDK_AFC,
            system_instruction="be terse",
            http_options=_NO_SDK_RETRIES,
        ),
    ),
    _ConfigCase(
        "system_prompt_parts",
        _binding(system_prompt=(TextPart(text="a"), TextPart(text="b"))),
        types.GenerateContentConfig(
            automatic_continuation=False,
            automatic_function_calling=_NO_SDK_AFC,
            system_instruction=types.Content(parts=[types.Part(text="a"), types.Part(text="b")]),
            http_options=_NO_SDK_RETRIES,
        ),
    ),
    _ConfigCase(
        "max_completion_tokens_and_temperature",
        _binding(max_completion_tokens=64, temperature=0.5),
        types.GenerateContentConfig(
            automatic_continuation=False,
            automatic_function_calling=_NO_SDK_AFC,
            temperature=0.5,
            max_output_tokens=64,
            http_options=_NO_SDK_RETRIES,
        ),
    ),
    _ConfigCase(
        "reasoning_level",
        _binding(reasoning_level="HIGH"),
        types.GenerateContentConfig(
            automatic_continuation=False,
            automatic_function_calling=_NO_SDK_AFC,
            thinking_config=types.ThinkingConfig(
                thinking_level=types.ThinkingLevel.HIGH, include_thoughts=True
            ),
            http_options=_NO_SDK_RETRIES,
        ),
    ),
    # Unmapped wire fields stay reachable as per-request HttpOptions.extra_body.
    # Without reasoning_level, generationConfig.thinkingConfig is a caller field.
    _ConfigCase(
        "extra_body",
        _binding(
            extra_body={
                "cachedContent": "caches/abc",
                "generationConfig": {"topK": 5, "thinkingConfig": {"thinkingBudget": 0}},
            }
        ),
        types.GenerateContentConfig(
            automatic_continuation=False,
            automatic_function_calling=_NO_SDK_AFC,
            http_options=types.HttpOptions(
                retry_options=types.HttpRetryOptions(attempts=1),
                extra_body={
                    "cachedContent": "caches/abc",
                    "generationConfig": {"topK": 5, "thinkingConfig": {"thinkingBudget": 0}},
                },
            ),
        ),
    ),
    # Function declarations precede provider-executed tools, and mode VALIDATED keeps both usable.
    _ConfigCase(
        "function_declarations_precede_provider_executed_tools",
        _binding(tool_schemas=(_echo_schema(),), provider_executed_tools=({"google_search": {}},)),
        types.GenerateContentConfig(
            automatic_continuation=False,
            automatic_function_calling=_NO_SDK_AFC,
            tools=[
                types.Tool(function_declarations=[_ECHO_DECLARATION]),
                types.Tool(google_search=types.GoogleSearch()),
            ],
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(
                    mode=types.FunctionCallingConfigMode.VALIDATED
                ),
                include_server_side_tool_invocations=True,
            ),
            http_options=_NO_SDK_RETRIES,
        ),
    ),
    *(
        _ConfigCase(
            f"provider_executed_tool_{'_'.join(provider_executed_tool)}",
            _binding(provider_executed_tools=(provider_executed_tool,)),
            types.GenerateContentConfig(
                automatic_continuation=False,
                automatic_function_calling=_NO_SDK_AFC,
                tools=[types.Tool.model_validate(provider_executed_tool)],
                tool_config=types.ToolConfig(include_server_side_tool_invocations=True),
                http_options=_NO_SDK_RETRIES,
            ),
        )
        for provider_executed_tool in _SUPPORTED_PROVIDER_EXECUTED_TOOLS
    ),
]


@pytest.mark.parametrize("case", _CONFIG_CASES, ids=[case.case_id for case in _CONFIG_CASES])
def test_binding_fields_build_the_config(case: _ConfigCase) -> None:
    assert _request_config(case.binding) == case.config


@pytest.mark.parametrize(
    ("tool_choice", "expected"),
    [
        ("auto", types.FunctionCallingConfig(mode=types.FunctionCallingConfigMode.AUTO)),
        ("required", types.FunctionCallingConfig(mode=types.FunctionCallingConfigMode.ANY)),
        ("none", types.FunctionCallingConfig(mode=types.FunctionCallingConfigMode.NONE)),
        (
            SpecificToolChoice(tool_name="echo"),
            types.FunctionCallingConfig(
                mode=types.FunctionCallingConfigMode.ANY, allowed_function_names=["echo"]
            ),
        ),
        (
            AllowedToolsChoice(mode="auto", tool_names=("lookup",)),
            types.FunctionCallingConfig(
                mode=types.FunctionCallingConfigMode.VALIDATED,
                allowed_function_names=["lookup"],
            ),
        ),
        (
            AllowedToolsChoice(mode="required", tool_names=("lookup",)),
            types.FunctionCallingConfig(
                mode=types.FunctionCallingConfigMode.ANY,
                allowed_function_names=["lookup"],
            ),
        ),
    ],
)
def test_tool_choice_mapping(
    tool_choice: ToolChoice, expected: types.FunctionCallingConfig
) -> None:
    """Neutral "required" is mode ANY. A specific choice is ANY narrowed to the one name."""
    lookup_schema = ToolSchema(
        name="lookup",
        description="Look up the city.",
        args_schema={"type": "object", "properties": {}},
    )
    config = _request_config(
        _binding(tool_schemas=(_echo_schema(), lookup_schema), tool_choice=tool_choice)
    )
    assert config.tools == [
        types.Tool(
            function_declarations=[
                _ECHO_DECLARATION,
                types.FunctionDeclaration(
                    name="lookup",
                    description="Look up the city.",
                    parameters_json_schema={"type": "object", "properties": {}},
                ),
            ]
        )
    ]
    assert config.tool_config == types.ToolConfig(function_calling_config=expected)


def _pricing_with_query_rate(provider_field: str, rate: float | None) -> GeminiPricingTable:
    """Price provider_field's queries at rate and every other charged tool at a usable rate."""
    return replace(
        _PRICING,
        google_search_usd_per_query=(rate if provider_field == "google_search" else 0.014),
        google_maps_usd_per_query=(rate if provider_field == "google_maps" else 0.014),
    )


_UNSUPPORTED_PROVIDER_EXECUTED_TOOLS: tuple[Mapping[str, object], ...] = (
    {},
    {"computer_use": {}},
    {"enterprise_web_search": {}},
    {"exa_ai_search": {}},
    {"function_declarations": []},
    {"google_search_retrieval": {}},
    {"mcp_servers": []},
    {"parallel_ai_search": {}},
    {"retrieval": {}},
)
"""Every installed `types.Tool` field outside the reviewed set, and a mapping populating none."""

_COLLIDING_EXTRA_BODIES: tuple[Mapping[str, object], ...] = (
    {"contents": []},
    {"systemInstruction": {"parts": []}},
    {"systeminstruction": {"parts": []}},
    {"SYSTEM_INSTRUCTION": {"parts": []}},
    {"tool_config": {}},
    {"serviceTier": "flex"},
    {"generationConfig": {"temperature": 0.1}},
    {"generation_config": {"maxOutputTokens": 5}},
    {"generationconfig": {"temperature": 9.9}},
    {"generationConfig": {"response_json_schema": {}}},
    {"generationConfig": {"MAXOUTPUTTOKENS": 5}},
)
"""google-genai 3.0.0 matches these alternate `extra_body` spellings to fields populated by the adapter."""

_NON_STRING_KEY_GENERATION_CONFIG: dict[object, object] = {1: "value", "temperature": 0.1}


class _BindDefect(NamedTuple):
    case_id: str
    binding: Binding
    match: str
    adapter: GeminiGenerateContentAdapter = _adapter()


_BIND_DEFECTS = [
    # An empty parts tuple can only come from a directly constructed Binding.
    _BindDefect("empty_system_prompt_parts", _binding(system_prompt=()), "at least one TextPart"),
    # No wire form disables parallel function calls.
    _BindDefect(
        "parallel_tool_calls_false", _binding(parallel_tool_calls=False), "parallel_tool_calls"
    ),
    _BindDefect(
        "reasoning_level_the_sdk_normalizes",
        _binding(reasoning_level="high"),
        "normalizes it to 'HIGH'",
    ),
    # Gemini ToolConfig cannot select or restrict provider-executed tools.
    _BindDefect(
        "provider_executed_tools_with_required_choice",
        _binding(provider_executed_tools=({"google_search": {}},), tool_choice="required"),
        "tool_choice='auto'",
    ),
    _BindDefect(
        "provider_executed_tools_with_allowed_tools_choice",
        _binding(
            tool_schemas=(_echo_schema(),),
            provider_executed_tools=({"google_search": {}},),
            tool_choice=AllowedToolsChoice(mode="auto", tool_names=("echo",)),
        ),
        "tool_choice='auto'",
    ),
    # Google Search image results have separate unimplemented billing.
    _BindDefect(
        "google_search_image_search",
        _binding(
            provider_executed_tools=({"google_search": {"search_types": {"image_search": {}}}},)
        ),
        "image search",
    ),
    # Every installed `types.Tool` field outside the reviewed set is rejected.
    *(
        _BindDefect(
            f"unsupported_provider_executed_tool_{'_'.join(provider_executed_tool) or 'empty'}",
            _binding(provider_executed_tools=(provider_executed_tool,)),
            "unsupported|validation",
        )
        for provider_executed_tool in _UNSUPPORTED_PROVIDER_EXECUTED_TOOLS
    ),
    # Deprecated Gemini 2.5 and non-Gemini-3+ models have no provider-executed tool path.
    _BindDefect(
        "provider_executed_tools_on_gemini_2_5",
        _binding(provider_executed_tools=({"google_search": {}},)),
        "Gemini 3 or newer",
        _adapter(model="gemini-2.5-flash"),
    ),
    _BindDefect(
        "provider_executed_tools_on_gemma_3",
        _binding(provider_executed_tools=({"google_search": {}},)),
        "Gemini 3 or newer",
        _adapter(model="gemma-3-27b-it"),
    ),
    _BindDefect(
        "provider_executed_tools_on_non_numeric_gemini_version",
        _binding(provider_executed_tools=({"google_search": {}},)),
        "Gemini 3 or newer",
        _adapter(model="gemini-3x-flash"),
    ),
    _BindDefect(
        "provider_executed_tools_on_vertex_ai",
        _binding(provider_executed_tools=({"google_search": {}},)),
        "Gemini Developer API",
        _adapter(
            client=genai.Client(api_key="offline", vertexai=True), provider_name="gcp.vertex_ai"
        ),
    ),
    # The pricing table must price each bound charged tool.
    *(
        _BindDefect(
            f"{provider_field}_price_none",
            _binding(provider_executed_tools=({provider_field: {}},)),
            "is None",
            _adapter(pricing=_pricing_with_query_rate(provider_field, None)),
        )
        for provider_field in ("google_search", "google_maps")
    ),
    # Binding rejects extra_body keys that duplicate adapter fields.
    *(
        _BindDefect(
            f"colliding_extra_body_{extra_body!r}",
            _binding(extra_body=extra_body),
            "collide",
        )
        for extra_body in _COLLIDING_EXTRA_BODIES
    ),
    _BindDefect(
        "thinking_config_with_reasoning_level",
        _binding(
            reasoning_level="HIGH",
            extra_body={"generationConfig": {"thinking_config": {"thinkingBudget": 0}}},
        ),
        "collide",
    ),
    # Non-object values, including `None`, would replace every `generationConfig` field populated by the adapter.
    _BindDefect(
        "generation_config_not_an_object",
        _binding(extra_body={"generationConfig": "junk"}),
        "object",
    ),
    _BindDefect(
        "generation_config_none", _binding(extra_body={"generationConfig": None}), "object"
    ),
    # Invalid `generationConfig` keys fail before collision detection.
    _BindDefect(
        "generation_config_non_string_key",
        _binding(extra_body={"generationConfig": _NON_STRING_KEY_GENERATION_CONFIG}),
        "only string keys",
    ),
    # The adapter reads one candidate per response.
    _BindDefect(
        "candidate_count_2",
        _binding(extra_body={"generation_config": {"candidate_count": 2}}),
        "candidateCount",
    ),
]


@pytest.mark.parametrize("defect", _BIND_DEFECTS, ids=[defect.case_id for defect in _BIND_DEFECTS])
def test_an_unsendable_binding_raises_at_bind(defect: _BindDefect) -> None:
    """A binding without a Gemini wire form fails before any request is built."""
    with pytest.raises(ValueError, match=defect.match):
        _ = defect.adapter.bind_text(defect.binding)


@pytest.mark.parametrize("model", ["gemini-4-neon", "models/gemini-4-carbon"])
def test_provider_executed_tools_bind_on_gemini_4(model: str) -> None:
    config = _request_config(
        _binding(provider_executed_tools=({"google_search": {}},)),
        _adapter(model=model),
    )
    assert config.tools == [types.Tool(google_search=types.GoogleSearch())]
    assert config.tool_config == types.ToolConfig(include_server_side_tool_invocations=True)


def test_structured_bind_sends_the_response_schema() -> None:
    request = (
        _adapter()
        .bind_structured(_binding(), _Answer)
        .build_request_params([UserMessage(content="hi")])
    )
    assert isinstance(request, _GeminiRequestParams)
    assert request.config == types.GenerateContentConfig(
        automatic_continuation=False,
        automatic_function_calling=_NO_SDK_AFC,
        response_mime_type="application/json",
        response_json_schema=without_schema_titles(TypeAdapter(_Answer).json_schema()),
        http_options=_NO_SDK_RETRIES,
    )


def test_service_tier_is_sent_and_fingerprinted() -> None:
    adapter = _adapter(service_tier="flex")
    assert _request_config(_binding(), adapter) == types.GenerateContentConfig(
        automatic_continuation=False,
        automatic_function_calling=_NO_SDK_AFC,
        service_tier=types.ServiceTier.FLEX,
        http_options=_NO_SDK_RETRIES,
    )
    assert (
        llm_from_adapter(adapter).config_fingerprint()
        != llm_from_adapter(_adapter()).config_fingerprint()
    )


def test_automatic_cache_breakpoints_has_no_effect_on_the_fingerprint() -> None:
    llm = llm_from_adapter(_adapter())
    assert (
        llm.config_fingerprint() == llm.bind(automatic_cache_breakpoints=True).config_fingerprint()
    )


# --- build_request_params ---


def test_build_request_params_isolates_the_bound_model_and_config() -> None:
    generation_config = {"topK": 5}
    binding = _binding(
        extra_body={"generation_config": generation_config}, tool_schemas=(_echo_schema(),)
    )
    adapter = _adapter()
    bound = adapter.bind_text(binding)
    messages = [UserMessage(content="hi")]
    request = bound.build_request_params(messages)
    assert isinstance(request, _GeminiRequestParams)
    expected_request = request.as_json()
    fingerprint_data = bound.config_fingerprint_data()

    adapter.model = "another-model"
    generation_config["candidateCount"] = 2
    assert request.config.tools is not None
    request.config.tools.clear()
    assert request.config.http_options is not None
    assert request.config.http_options.extra_body is not None
    request.config.http_options.extra_body.clear()

    following_request = bound.build_request_params(messages)
    assert isinstance(following_request, _GeminiRequestParams)
    assert following_request.as_json() == expected_request
    assert bound.config_fingerprint_data() == fingerprint_data
    with pytest.raises(ValueError, match="candidateCount"):
        _ = adapter.bind_text(binding)


def test_user_message_forms() -> None:
    """UserMessage maps ImagePart and AudioPart to Part.inline_data.

    ImageUrlPart maps to Part.file_data.
    """
    request = _built_request([
        UserMessage(content="hi"),
        UserMessage(
            content=(
                TextPart(text="look:"),
                ImagePart(data=b"\x89PNG", media_type="image/png"),
                ImageUrlPart(url="gs://bucket/image.png", media_type="image/png"),
                AudioPart(data=b"WAV", media_type="audio/wav"),
                ImageUrlPart(url="https://example.com/image.png"),
            )
        ),
    ])
    assert request.contents[0] == types.Content(role="user", parts=[types.Part(text="hi")])
    assert request.contents[1] == types.Content(
        role="user",
        parts=[
            types.Part(text="look:"),
            types.Part(inline_data=types.Blob(data=b"\x89PNG", mime_type="image/png")),
            types.Part(
                file_data=types.FileData(
                    file_uri="gs://bucket/image.png",
                    mime_type="image/png",
                )
            ),
            types.Part(inline_data=types.Blob(data=b"WAV", mime_type="audio/wav")),
            types.Part(file_data=types.FileData(file_uri="https://example.com/image.png")),
        ],
    )


def test_tool_results_group_and_recover_names() -> None:
    assistant_message = AssistantMessage(
        content=(
            ToolCall(id="call-a", name="f", args_json='{"x": 1}'),
            ToolCall(id="g", name="g", args_json="{}"),
        )
    )
    request = _built_request([
        UserMessage(content="go"),
        assistant_message,
        ToolMessage(tool_call_id="call-a", content="ra"),
        ToolMessage(tool_call_id="g", content="rb", is_error=True),
        UserMessage(content="next"),
    ])
    assert [content.role for content in request.contents] == ["user", "model", "user", "user"]
    model_parts = request.contents[1].parts
    assert model_parts is not None
    assert model_parts[0].function_call == types.FunctionCall(id="call-a", name="f", args={"x": 1})
    assert model_parts[1].function_call == types.FunctionCall(id=None, name="g", args={})
    tool_parts = request.contents[2].parts
    assert tool_parts is not None
    assert tool_parts[0].function_response == types.FunctionResponse(
        id="call-a", name="f", response={"output": "ra"}
    )
    assert tool_parts[1].function_response == types.FunctionResponse(
        id=None, name="g", response={"error": "rb"}
    )


def test_tool_message_maps_image_part_image_url_part_and_audio_part() -> None:
    request = _built_request([
        AssistantMessage(content=(ToolCall(id="c", name="f", args_json="{}"),)),
        ToolMessage(
            tool_call_id="c",
            content=(
                TextPart(text="a"),
                ImagePart(data=b"IMG", media_type="image/png"),
                ImageUrlPart(url="gs://bucket/image.png", media_type="image/png"),
                AudioPart(data=b"WAV", media_type="audio/wav"),
                TextPart(text="b"),
            ),
        ),
    ])
    tool_parts = request.contents[1].parts
    assert tool_parts is not None
    function_response = tool_parts[0].function_response
    assert function_response is not None
    assert function_response.response == {"output": "ab"}
    assert function_response.parts == [
        types.FunctionResponsePart(
            inline_data=types.FunctionResponseBlob(data=b"IMG", mime_type="image/png")
        ),
        types.FunctionResponsePart(
            file_data=types.FunctionResponseFileData(
                file_uri="gs://bucket/image.png",
                mime_type="image/png",
            )
        ),
        types.FunctionResponsePart(
            inline_data=types.FunctionResponseBlob(data=b"WAV", mime_type="audio/wav")
        ),
    ]


def _cache_breakpoint_part_messages(
    part: ContentPart, message_class: type[UserMessage] | type[ToolMessage]
) -> tuple[Message, ...]:
    if message_class is UserMessage:
        return (UserMessage(content=(part,)),)
    return (
        AssistantMessage(content=(ToolCall(id="c", name="f", args_json="{}"),)),
        ToolMessage(tool_call_id="c", content=(part,)),
    )


@pytest.mark.parametrize("message_class", [UserMessage, ToolMessage])
@pytest.mark.parametrize(
    "part",
    [
        TextPart(text=""),
        TextPart(text="context"),
        ImagePart(data=b"png", media_type="image/png"),
        ImageUrlPart(url="gs://bucket/image.png", media_type="image/png"),
        AudioPart(data=b"WAV", media_type="audio/wav"),
    ],
)
def test_cache_breakpoints_preserve_requests(
    part: ContentPart, message_class: type[UserMessage] | type[ToolMessage]
) -> None:
    bound_adapter = _adapter().bind_text(_binding())
    unmarked = bound_adapter.build_request_params(
        _cache_breakpoint_part_messages(part, message_class)
    )
    marked = bound_adapter.build_request_params(
        _cache_breakpoint_part_messages(
            part.model_copy(update={"cache_breakpoint": True}), message_class
        )
    )
    assert not isinstance(unmarked, RejectedMessages)
    assert not isinstance(marked, RejectedMessages)
    assert marked.as_json() == unmarked.as_json()


def test_system_cache_breakpoints_preserve_requests() -> None:
    def request(*, cache_breakpoint: bool) -> str:
        params = (
            _adapter()
            .bind_text(
                _binding(
                    system_prompt=(
                        TextPart(text="", cache_breakpoint=cache_breakpoint),
                        TextPart(text="context", cache_breakpoint=cache_breakpoint),
                    )
                )
            )
            .build_request_params((UserMessage(content="question"),))
        )
        assert not isinstance(params, RejectedMessages)
        return params.as_json()

    assert request(cache_breakpoint=True) == request(cache_breakpoint=False)


class _InvalidMessages(NamedTuple):
    case_id: str
    messages: tuple[Message, ...]
    reason_fragments: tuple[str, ...]


_INVALID_MESSAGES = [
    # `FunctionResponse` needs the function name from the earlier `ToolCall` matched by `ToolMessage.tool_call_id`.
    _InvalidMessages(
        "tool_message_without_its_call",
        (ToolMessage(tool_call_id="ghost", content="r"),),
        ("ghost",),
    ),
    # The wire field holds the parsed arguments object, so text that is not JSON has nowhere to go.
    _InvalidMessages(
        "tool_call_args_not_json",
        (AssistantMessage(content=(ToolCall(id="c", name="f", args_json="{not json"),)),),
        ("args_json",),
    ),
    _InvalidMessages(
        "tool_call_args_not_an_object",
        (AssistantMessage(content=(ToolCall(id="c", name="f", args_json="[1]"),)),),
        ("JSON object",),
    ),
    # A foreign ReasoningPart.raw cannot restore a Gemini Part.
    _InvalidMessages(
        "foreign_reasoning_part",
        (
            AssistantMessage(
                content=(
                    ReasoningPart(
                        raw={"type": "thinking", "thinking": "x", "signature": "s"}, text="x"
                    ),
                )
            ),
        ),
        ("ReasoningPart",),
    ),
]


@pytest.mark.parametrize(
    "case", _INVALID_MESSAGES, ids=[case.case_id for case in _INVALID_MESSAGES]
)
def test_unsendable_messages_build_rejected_messages(case: _InvalidMessages) -> None:
    """Messages without a Gemini wire form become RejectedMessages naming what cannot be sent."""
    invalid = _adapter().bind_text(_binding()).build_request_params(case.messages)
    assert isinstance(invalid, RejectedMessages)
    for fragment in case.reason_fragments:
        assert fragment in invalid.error_text


# --- the thought-signature pairing ---


def _interpreted_assistant_message(response: types.GenerateContentResponse) -> AssistantMessage:
    return finished_response(_adapter().bind_text(_binding()), response).assistant_message


def _dump(part: types.Part) -> dict[str, JsonValue]:
    return part.model_dump(mode="json", exclude_none=True)


_SIGNED_CALL = types.Part(
    thought_signature=b"\x00\x01sig", function_call=types.FunctionCall(name="f", args={"x": 1})
)
# The signature is not valid UTF-8, so only a byte-preserving encoding in ReasoningPart.raw replays it.
_SIGNED_ANSWER = types.Part(text="final answer", thought_signature=b"\x00\xffsig")
_SIGNED_EMPTY_ANSWER = types.Part(text="", thought_signature=b"\x00\xffsig")
_THOUGHT = types.Part(thought=True, text="thinking...")


class _ReadPartsCase(NamedTuple):
    case_id: str
    wire_parts: tuple[types.Part, ...]
    content: tuple[AssistantPart, ...]


_READ_PARTS_CASES = [
    # ReasoningPart.raw preserves the signature bytes. ToolCall remains dispatchable.
    _ReadPartsCase(
        "signed_function_call",
        (_SIGNED_CALL,),
        (ReasoningPart(raw=_dump(_SIGNED_CALL)), ToolCall(id="f", name="f", args_json='{"x": 1}')),
    ),
    # Non-thought text carrying a signature stays readable as answer text.
    _ReadPartsCase(
        "signed_answer_text",
        (_SIGNED_ANSWER,),
        (ReasoningPart(raw=_dump(_SIGNED_ANSWER)), TextPart(text="final answer")),
    ),
    # Signed empty answer text keeps its boundary and replays through the signed part.
    _ReadPartsCase(
        "signed_empty_answer_text",
        (_SIGNED_EMPTY_ANSWER,),
        (ReasoningPart(raw=_dump(_SIGNED_EMPTY_ANSWER)), TextPart(text="")),
    ),
    # Thought text reaches ReasoningPart.text and stays outside the answer text.
    _ReadPartsCase(
        "thought_text",
        (_THOUGHT, types.Part(text="answer")),
        (ReasoningPart(raw=_dump(_THOUGHT), text="thinking..."), TextPart(text="answer")),
    ),
]


@pytest.mark.parametrize(
    "case", _READ_PARTS_CASES, ids=[case.case_id for case in _READ_PARTS_CASES]
)
def test_candidate_parts_read_into_the_assistant_message_and_replay_as_themselves(
    case: _ReadPartsCase,
) -> None:
    assistant_message = _interpreted_assistant_message(_response(case.wire_parts))
    assert assistant_message.content == case.content
    request = _built_request([UserMessage(content="go"), assistant_message])
    assert request.contents[1].parts == list(case.wire_parts)


# --- as_json ---


def test_as_json_holds_the_request_without_transport_config() -> None:
    request = _built_request(
        [UserMessage(content="hi")],
        _binding(
            temperature=0.5,
            extra_body={"cachedContent": "caches/abc"},
        ),
    )
    body = json.loads(request.as_json())
    assert body["model"] == "gemini-3.5-flash"
    assert body["contents"] == [{"role": "user", "parts": [{"text": "hi"}]}]
    assert body["config"]["temperature"] == 0.5
    assert "http_options" not in body["config"]
    assert body["extra_body"] == {"cachedContent": "caches/abc"}


# --- interpret ---


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (
            _response([types.Part(function_call=types.FunctionCall(name="f", args={}))]),
            "tool_call",
        ),
        (_response(None, finish_reason=types.FinishReason.SAFETY), "refusal"),
        (_response(None, finish_reason=types.FinishReason.MODEL_ARMOR), "refusal"),
        (
            _response(
                [
                    types.Part(text="hey"),
                    types.Part(function_call=types.FunctionCall(name="f", args={})),
                ],
                finish_reason=types.FinishReason.MAX_TOKENS,
            ),
            "max_completion_tokens",
        ),
    ],
    ids=["function_call", "safety", "model_armor", "max_tokens"],
)
def test_a_finished_candidate_gives_its_stop_reason(
    response: types.GenerateContentResponse, expected: StopReason
) -> None:
    finished = finished_response(_adapter().bind_text(_binding()), response)
    assert finished.stop_reason == expected
    assert finished.cannot_continue is None


def test_an_unfinished_finish_reason_cannot_continue_and_names_the_finish_reason() -> None:
    finished = finished_response(
        _adapter().bind_text(_binding()),
        _response([types.Part(text="?")], finish_reason=types.FinishReason.LANGUAGE),
    )
    assert finished.cannot_continue is not None
    assert "LANGUAGE" in finished.cannot_continue


def test_identity_reads_the_response_fields() -> None:
    bound_adapter = _adapter().bind_text(_binding())
    identity = bound_adapter.identity_from_raw(
        _response([types.Part(text="hi")]), request_id="req-gemini"
    )
    assert (identity.model_served, identity.response_id, identity.request_id) == (
        "gemini-3.5-flash",
        "resp-1",
        "req-gemini",
    )
    bare = bound_adapter.identity_from_raw(types.GenerateContentResponse(), request_id=None)
    assert (bare.model_served, bare.response_id) == ("", "")


# --- billing ---


def test_the_usage_partition() -> None:
    billing = _billing_from_usage(
        _usage_metadata(), _PRICING, provider_executed_tool_cost_in_usd=0.0
    )
    usage = billing.usage
    assert usage.input_tokens_cache_read == 40
    assert usage.input_tokens_cache_none == 80
    assert usage.input_tokens_cache_write == 0
    assert usage.output_tokens == 60
    assert usage.output_tokens_reasoning == 10
    assert usage.input_tokens_cache_read_cost_in_usd == pytest.approx(40 * 0.1 / 1_000_000)
    assert usage.input_tokens_cache_none_cost_in_usd == pytest.approx(80 * 1.0 / 1_000_000)
    assert usage.input_tokens_cache_write_cost_in_usd == 0.0
    assert usage.output_tokens_cost_in_usd == pytest.approx(60 * 10.0 / 1_000_000)
    assert billing.service_tier == "ON_DEMAND"


def _search_call(queries: object) -> list[types.Part]:
    return _provider_call_parts(
        tool_call_id="search-1", tool_type=types.ToolType.GOOGLE_SEARCH_WEB, queries=queries
    )


class _ToolCost(NamedTuple):
    case_id: str
    response: types.GenerateContentResponse
    provider_executed_tool_fields: frozenset[str]
    cost_in_usd: float
    pricing: GeminiPricingTable = _PRICING
    billing_complete: bool = True


_TOOL_COSTS = [
    # Gemini bills unique nonempty Search queries across the complete response.
    _ToolCost(
        "search_counts_unique_nonempty_queries",
        _response(
            [
                *_provider_call_parts(
                    tool_call_id="search-1",
                    tool_type=types.ToolType.GOOGLE_SEARCH_WEB,
                    queries=["first", "", "second"],
                ),
                *_provider_call_parts(
                    tool_call_id="search-2",
                    tool_type=types.ToolType.GOOGLE_SEARCH_WEB,
                    queries=["second", "third"],
                ),
            ],
            usage_metadata=_usage_metadata(),
        ),
        frozenset({"google_search"}),
        3 * 0.014,
    ),
    # Search deduplicates queries while Maps counts every returned query entry.
    _ToolCost(
        "search_deduplicates_and_maps_counts_every_query",
        _response(
            [
                *_search_call(["same", "same", "different"]),
                *_provider_call_parts(
                    tool_call_id="maps-1",
                    tool_type=types.ToolType.GOOGLE_MAPS,
                    queries=["same", "same", "different"],
                ),
            ],
            usage_metadata=_usage_metadata(),
        ),
        frozenset({"google_search", "google_maps"}),
        2 * 0.01 + 3 * 0.02,
        replace(_PRICING, google_search_usd_per_query=0.01, google_maps_usd_per_query=0.02),
    ),
    # Code execution, URL context, and file search add no separate fee.
    _ToolCost(
        "free_provider_executed_tools",
        _response(
            [
                types.Part(
                    executable_code=types.ExecutableCode(
                        code="print(1)", language=types.Language.PYTHON
                    )
                ),
                *_provider_call_parts(
                    tool_call_id="url-1", tool_type=types.ToolType.URL_CONTEXT, queries=[]
                ),
                *_provider_call_parts(
                    tool_call_id="file-1", tool_type=types.ToolType.FILE_SEARCH, queries=[]
                ),
            ],
            usage_metadata=_usage_metadata(),
        ),
        frozenset({"code_execution", "url_context", "file_search"}),
        0.0,
    ),
    # Per-query prices apply at a served tier without token rates.
    _ToolCost(
        "tier_without_token_rates",
        _response(
            _search_call(["query"]),
            usage_metadata=_usage_metadata(traffic_type=types.TrafficType.PROVISIONED_THROUGHPUT),
        ),
        frozenset({"google_search"}),
        0.014,
    ),
    # Unexpected query shapes cannot produce an exact provider-executed cost.
    *(
        _ToolCost(
            f"unexpected_{field}_queries_{queries!r}",
            _response(
                _provider_call_parts(tool_call_id="call-1", tool_type=tool_type, queries=queries),
                usage_metadata=_usage_metadata(),
            ),
            frozenset({field}),
            float("nan"),
        )
        for tool_type, field, queries in (
            (types.ToolType.GOOGLE_SEARCH_WEB, "google_search", ["valid", 1]),
            (types.ToolType.GOOGLE_SEARCH_WEB, "google_search", "valid"),
            (types.ToolType.GOOGLE_MAPS, "google_maps", [""]),
            (types.ToolType.GOOGLE_MAPS, "google_maps", ["valid", 1]),
        )
    ),
    # A partial response cannot prove the final Search query count.
    _ToolCost(
        "partial_response",
        _response([], usage_metadata=_usage_metadata()),
        frozenset({"google_search"}),
        float("nan"),
        billing_complete=False,
    ),
]


@pytest.mark.parametrize("case", _TOOL_COSTS, ids=[case.case_id for case in _TOOL_COSTS])
def test_provider_executed_tool_cost(case: _ToolCost) -> None:
    usage = _billing_from_response(
        case.response,
        case.pricing,
        provider_executed_tool_fields=case.provider_executed_tool_fields,
        billing_complete=case.billing_complete,
    ).usage
    assert usage.provider_executed_tool_cost_in_usd == pytest.approx(case.cost_in_usd, nan_ok=True)


def test_tool_execution_input_does_not_cross_the_long_context_threshold() -> None:
    billing = _billing_from_usage(
        _usage_metadata(prompt_token_count=200, tool_use_prompt_token_count=50),
        _LONG_PROMPT_TABLE,
        provider_executed_tool_cost_in_usd=0.0,
    )
    assert billing.usage.input_tokens_cache_none == 210
    assert billing.usd_per_million_tokens.input_tokens_cache_none == 1.0


def test_billing_at_a_tier_the_table_has_no_field_for_is_nan() -> None:
    assert (
        _PRICING.rates_for(service_tier="NEW_TIER", prompt_token_count=0) is UNPRICED_TOKEN_RATES
    )


def test_traffic_type_selects_the_rates() -> None:
    pricing = replace(
        _PRICING,
        on_demand_flex=GeminiRates(
            input_tokens_cache_none=0.5,
            input_tokens_cache_read=0.05,
            output_tokens=5.0,
        ),
    )
    flexed = _billing_from_usage(
        _usage_metadata(traffic_type=types.TrafficType.ON_DEMAND_FLEX),
        pricing,
        provider_executed_tool_cost_in_usd=0.0,
    )
    assert flexed.service_tier == "ON_DEMAND_FLEX"
    assert flexed.usd_per_million_tokens.input_tokens_cache_none == 0.5
    unspecified = _billing_from_usage(
        _usage_metadata(traffic_type=types.TrafficType.TRAFFIC_TYPE_UNSPECIFIED),
        pricing,
        provider_executed_tool_cost_in_usd=0.0,
    )
    assert unspecified.service_tier == "ON_DEMAND"
    assert unspecified.usd_per_million_tokens.input_tokens_cache_none == 1.0


# --- streaming ---


def test_items_translate_parts_with_reasoning_separators() -> None:
    """Thought text streams as deltas. Each part boundary emits a separator. Answer text streams bare.

    A signature ends a part across chunks, and a following entry of one chunk's list ends it within one.
    """
    items = _drained(
        _gemini_stream([
            _response([types.Part(thought=True, text="think a")], finish_reason=None),
            _response(
                [types.Part(thought=True, text=" more", thought_signature=b"s1")],
                finish_reason=None,
            ),
            _response(
                [
                    types.Part(thought=True, text="part two"),
                    types.Part(thought=True, text="three"),
                ],
                finish_reason=None,
            ),
            _response(
                [
                    types.Part(text="answer"),
                    types.Part(function_call=types.FunctionCall(id="c1", name="f", args={"x": 1})),
                ],
                finish_reason=types.FinishReason.STOP,
            ),
        ])
    )
    assert items == [
        ReasoningDelta(text="think a"),
        ReasoningDelta(text=" more"),
        ReasoningDelta(text=REASONING_PART_SEPARATOR),
        ReasoningDelta(text="part two"),
        ReasoningDelta(text=REASONING_PART_SEPARATOR),
        ReasoningDelta(text="three"),
        "answer",
        ToolCall(id="c1", name="f", args_json='{"x": 1}'),
    ]


@pytest.mark.parametrize(
    ("separator_part", "shares_chunk"),
    [
        (types.Part(text="answer"), False),
        (types.Part(function_call=types.FunctionCall(name="f", args={})), False),
        (types.Part(thought=True, text=""), True),
        (types.Part(thought=True, text="", thought_signature=b"s"), False),
    ],
)
def test_reasoning_separators_follow_assembled_part_boundaries(
    separator_part: types.Part, *, shares_chunk: bool
) -> None:
    first = types.Part(thought=True, text="first")
    second = types.Part(thought=True, text="second")
    parts_by_chunk = (
        ([first, separator_part], [second])
        if shares_chunk
        else ([first], [separator_part], [second])
    )
    stream = _gemini_stream([
        *(_response(parts, finish_reason=None) for parts in parts_by_chunk),
        _response([]),
    ])
    reasoning = [item.text for item in _drained(stream) if isinstance(item, ReasoningDelta)]
    assert reasoning == ["first", REASONING_PART_SEPARATOR, "second"]


def test_assembly_merges_text_slices_and_signatures_end_parts() -> None:
    chunks = [
        _response([types.Part(thought=True, text="think a")], finish_reason=None),
        _response(
            [types.Part(thought=True, text=" more", thought_signature=b"s1")], finish_reason=None
        ),
        _response([types.Part(text="ans")], finish_reason=None),
        _response(
            [types.Part(text="wer")],
            finish_reason=types.FinishReason.STOP,
            usage_metadata=_usage_metadata(),
            grounding_metadata=types.GroundingMetadata(web_search_queries=["weather"]),
        ),
    ]
    assembled = assembled_response(chunks)
    assert assembled == _response(
        [
            types.Part(thought=True, text="think a more", thought_signature=b"s1"),
            types.Part(text="answer"),
        ],
        usage_metadata=_usage_metadata(),
        grounding_metadata=types.GroundingMetadata(web_search_queries=["weather"]),
    )


def test_assembly_preserves_candidate_metadata_and_ignores_empty_trailing_metadata() -> None:
    grounding = types.GroundingMetadata(web_search_queries=["weather"])
    url_context = types.UrlContextMetadata(
        url_metadata=[
            types.UrlMetadata(
                retrieved_url="https://example.com",
                url_retrieval_status=types.UrlRetrievalStatus.URL_RETRIEVAL_STATUS_SUCCESS,
            )
        ]
    )
    citations = types.CitationMetadata(citations=[types.Citation(uri="https://example.com")])
    safety_ratings = [
        types.SafetyRating(
            category=types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
            probability=types.HarmProbability.NEGLIGIBLE,
        )
    ]
    chunks = [
        types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=types.Content(role="model", parts=[types.Part(text="ans")]),
                    grounding_metadata=grounding,
                    url_context_metadata=url_context,
                    citation_metadata=citations,
                    safety_ratings=safety_ratings,
                )
            ]
        ),
        types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=types.Content(role="model", parts=[types.Part(text="wer")]),
                    finish_reason=types.FinishReason.CONTINUATION,
                    finish_message="per-request limit",
                    grounding_metadata=types.GroundingMetadata(
                        retrieval_metadata=types.RetrievalMetadata(),
                        web_search_queries=[],
                    ),
                    url_context_metadata=types.UrlContextMetadata(url_metadata=[]),
                    citation_metadata=types.CitationMetadata(citations=[]),
                    safety_ratings=[],
                    continuation_token=b"tok",
                )
            ]
        ),
    ]
    assembled = assembled_response(chunks)
    assert assembled.candidates == [
        types.Candidate(
            content=types.Content(role="model", parts=[types.Part(text="answer")]),
            finish_reason=types.FinishReason.CONTINUATION,
            finish_message="per-request limit",
            grounding_metadata=grounding,
            url_context_metadata=url_context,
            citation_metadata=citations,
            safety_ratings=safety_ratings,
            continuation_token=b"tok",
        )
    ]


def test_assembly_merges_split_grounding_metadata_and_keeps_blocked_streams_without_candidates() -> (
    None
):
    chunk = types.GroundingChunk(web=types.GroundingChunkWeb(uri="https://example.com"))
    chunks = [
        types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=types.Content(role="model", parts=[types.Part(text="ans")]),
                    grounding_metadata=types.GroundingMetadata(web_search_queries=["weather"]),
                )
            ]
        ),
        types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=types.Content(role="model", parts=[types.Part(text="wer")]),
                    finish_reason=types.FinishReason.STOP,
                    grounding_metadata=types.GroundingMetadata(grounding_chunks=[chunk]),
                )
            ]
        ),
    ]
    assembled = assembled_response(chunks)
    assert assembled.candidates == [
        types.Candidate(
            content=types.Content(role="model", parts=[types.Part(text="answer")]),
            finish_reason=types.FinishReason.STOP,
            grounding_metadata=types.GroundingMetadata(
                web_search_queries=["weather"],
                grounding_chunks=[chunk],
            ),
        )
    ]

    blocked = assembled_response([
        types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    safety_ratings=[
                        types.SafetyRating(
                            category=types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
                            probability=types.HarmProbability.HIGH,
                        )
                    ]
                )
            ],
            prompt_feedback=types.GenerateContentResponsePromptFeedback(
                block_reason=types.BlockedReason.SAFETY
            ),
        )
    ])
    assert blocked.candidates is None
    assert _adapter().bind_text(_binding()).interpret(blocked) == Refusal(
        assistant_message=AssistantMessage(content=())
    )


def test_combined_tools_stream_without_afc_warning(caplog: pytest.LogCaptureFixture) -> None:
    sent: list[dict[str, object]] = []

    async def scenario() -> str:
        async with _recording_http_client(sent) as http_client:
            client = genai.Client(
                api_key="offline",
                vertexai=False,
                http_options=types.HttpOptions(httpx_async_client=http_client),
            )
            bound = _adapter(client=client, model="gemini-4-neon").bind_text(
                _binding(
                    tool_schemas=(_echo_schema(),),
                    provider_executed_tools=({"google_search": {}},),
                )
            )
            request = bound.build_request_params([UserMessage(content="hi")])
            assert isinstance(request, _GeminiRequestParams)
            stream = await bound.open_stream(request, request_count=0)
            items = [item async for item in stream.items()]
            return "".join(item for item in items if isinstance(item, str))

    with caplog.at_level(logging.WARNING, logger="google_genai"):
        assert run_with_timeout(scenario()) == "hey"
    assert len(sent) == 1
    assert not caplog.records


def test_a_mid_stream_error_propagates_from_items() -> None:

    async def failing_iterator() -> AsyncIterator[types.GenerateContentResponse]:
        yield _response([types.Part(text="he")], finish_reason=None)
        raise errors.APIError(503, {"error": {"code": 503, "message": "overloaded"}})

    stream = _GeminiStream(chunks=failing_iterator(), pricing=_PRICING)
    with pytest.raises(errors.APIError):
        _ = _drained(stream)


def test_a_blocked_prompt_stream_ends_cleanly_and_interprets_as_refusal() -> None:
    stream = _gemini_stream([
        _response(None, finish_reason=None, block_reason=types.BlockedReason.SAFETY)
    ])
    assert _drained(stream) == []

    async def final() -> types.GenerateContentResponse:
        return await stream.final()

    outcome = _adapter().bind_text(_binding()).interpret(run_with_timeout(final()))
    assert outcome.kind == "refusal"
    assert outcome.assistant_message.content == ()


def test_provider_billing_follows_usage_arrival() -> None:
    """Return Billing only after usage_metadata arrives."""

    async def scenario() -> tuple[ProviderBilling | None, ProviderBilling | None]:
        stream = _gemini_stream([
            _response([types.Part(text="he")], finish_reason=None),
            _response(
                [types.Part(text="y")],
                finish_reason=types.FinishReason.STOP,
                usage_metadata=_usage_metadata(),
            ),
        ])
        items = stream.items()
        _ = await anext(items)
        before = stream.provider_billing()
        _ = [item async for item in items]
        return before, stream.provider_billing()

    before, after = run_with_timeout(scenario())
    assert before is None
    assert after is not None
    assert after.billing.usage.output_tokens == 60
    assert after.billing.service_tier == "ON_DEMAND"


def test_cutoff_gemini_provider_executed_tool_billing_is_nan() -> None:

    async def chunks() -> AsyncIterator[types.GenerateContentResponse]:
        responses: tuple[types.GenerateContentResponse, ...] = ()
        for response in responses:
            yield response

    async def scenario() -> ProviderBilling | None:
        stream = _GeminiStream(
            chunks=chunks(),
            pricing=_PRICING,
            provider_executed_tool_fields=frozenset({"google_search"}),
            first_chunk=_response(
                [*_search_call(["query"]), types.Part(text="partial")], finish_reason=None
            ),
        )
        items = stream.items()
        assert await anext(items) == "partial"
        billing = stream.provider_billing()
        await stream.close()
        return billing

    billing = run_with_timeout(scenario())
    assert billing is not None
    assert math.isnan(billing.billing.usage.provider_executed_tool_cost_in_usd)


def test_stream_billing_collects_provider_queries_from_every_chunk() -> None:

    async def chunks() -> AsyncIterator[types.GenerateContentResponse]:
        yield _response(_search_call(["first"]), finish_reason=None)
        yield _response(
            _provider_call_parts(
                tool_call_id="search-2",
                tool_type=types.ToolType.GOOGLE_SEARCH_WEB,
                queries=["second"],
            ),
            usage_metadata=_usage_metadata(),
        )

    async def scenario() -> ProviderBilling | None:
        stream = _GeminiStream(
            chunks=chunks(),
            pricing=_PRICING,
            provider_executed_tool_fields=frozenset({"google_search"}),
        )
        _ = [item async for item in stream.items()]
        return stream.provider_billing()

    billing = run_with_timeout(scenario())
    assert billing is not None
    assert billing.billing.usage.provider_executed_tool_cost_in_usd == pytest.approx(0.028)


def test_close_closes_the_sdk_iterator() -> None:
    """close() calls the async generator's aclose, so the connection is released."""
    closed = False

    async def chunk_iterator() -> AsyncIterator[types.GenerateContentResponse]:
        nonlocal closed
        try:
            yield _response([types.Part(text="he")], finish_reason=None)
        finally:
            closed = True

    async def scenario() -> None:
        stream = _GeminiStream(chunks=chunk_iterator(), pricing=_PRICING)
        items = stream.items()
        _ = await anext(items)
        await stream.close()

    run_with_timeout(scenario())
    assert closed


def _text_bound_adapter(http_client: httpx2.AsyncClient) -> BoundAdapter:
    client = genai.Client(
        api_key="offline",
        vertexai=False,
        http_options=types.HttpOptions(api_version="v1", httpx_async_client=http_client),
    )
    return _adapter(client=client).bind_text(_binding())


_TWO_CHUNK_SSE_BODY = (
    b'data: {"candidates": [{"content": {"role": "model", "parts": [{"text": "he"}]}}]}\r\n\r\n'
    b'data: {"candidates": [{"content": {"role": "model", "parts": [{"text": "y"}]},'
    b' "finishReason": "STOP"}]}\r\n\r\n'
)
"""A streamGenerateContent server-sent-event body of two chunks, the second carrying finishReason STOP."""


def _recording_http_client(sent: list[dict[str, object]]) -> httpx2.AsyncClient:
    def serve(request: httpx2.Request) -> httpx2.Response:
        sent.append(json.loads(request.content))
        return httpx2.Response(
            200, content=_TWO_CHUNK_SSE_BODY, headers={"content-type": "text/event-stream"}
        )

    return httpx2.AsyncClient(transport=httpx2.MockTransport(serve))


@pytest.mark.parametrize("vertexai", [False, True])
def test_gemini_fingerprints_the_body_after_the_sdk_merges_extra_body(*, vertexai: bool) -> None:
    sent: list[dict[str, object]] = []

    async def scenario() -> None:
        async with _recording_http_client(sent) as http_client:
            client = genai.Client(
                api_key="offline",
                vertexai=vertexai,
                http_options=types.HttpOptions(httpx_async_client=http_client),
            )
            provider_name = "gcp.vertex_ai" if vertexai else "gcp.gemini"
            llm = llm_from_adapter(
                _adapter(client=client, provider_name=provider_name), temperature=0.1
            )
            aliases = {"generationConfig": {"topK": 2}, "generation_config": {"topK": 4}}
            configurations = [
                llm.bind(extra_body=aliases),
                llm.bind(extra_body=dict(reversed(aliases.items()))),
                llm.bind(extra_body={"generation_config": {"topK": 2}}),
                llm.bind(extra_body={"generationConfig": {"topK": 2}}),
                llm.bind(reasoning_level="HIGH"),
                llm.bind(
                    extra_body={
                        "generationConfig": {
                            "thinkingConfig": {"include_thoughts": True, "thinking_level": "HIGH"}
                        }
                    }
                ),
            ]
            for configured in configurations:
                assert (await configured.generate_one("hi")).output == "hey"
            fingerprints = [configured.config_fingerprint() for configured in configurations]
            assert sent[0]["generationConfig"] == {"temperature": 0.1, "topK": 4}
            assert sent[1]["generationConfig"] == {"temperature": 0.1, "topK": 2}
            assert fingerprints[0] != fingerprints[1]
            assert sent[1] == sent[2] == sent[3]
            assert fingerprints[1] == fingerprints[2] == fingerprints[3]
            assert sent[4] == sent[5]
            assert fingerprints[4] == fingerprints[5]

    run_with_timeout(scenario())


def test_gemini_binding_captures_or_replaces_client_extra_body() -> None:
    sent: list[dict[str, object]] = []

    async def scenario() -> None:
        async with _recording_http_client(sent) as http_client:
            options = types.HttpOptions(httpx_async_client=http_client, extra_body={})
            client = genai.Client(api_key="offline", vertexai=False, http_options=options)
            adapter = _adapter(client=client)
            empty = llm_from_adapter(adapter)
            assert options.extra_body is not None
            generation_config = {"topK": 2}
            options.extra_body.update({
                "cachedContent": "A",
                "generationConfig": generation_config,
            })
            inherited = llm_from_adapter(adapter)
            cleared = inherited.bind(extra_body={})
            options.extra_body["cachedContent"] = "B"
            generation_config["topK"] = 4
            changed = llm_from_adapter(adapter)
            assert inherited.config_fingerprint() != changed.config_fingerprint()
            assert empty.config_fingerprint() == cleared.config_fingerprint()
            for configured in (empty, inherited, cleared, changed):
                assert (await configured.generate_one("hi")).output == "hey"
            assert sent[0] == sent[2]
            assert "cachedContent" not in sent[0]
            assert sent[1]["cachedContent"] == "A"
            assert sent[1]["generationConfig"] == {"topK": 2}
            assert sent[3]["cachedContent"] == "B"
            assert sent[3]["generationConfig"] == {"topK": 4}
            for fields, message in (
                ({"contents": [{"role": "user"}]}, "contents"),
                ({"generationConfig": {"candidateCount": 2}}, "candidateCount"),
            ):
                options.extra_body.update(fields)
                with pytest.raises(ValueError, match=message):
                    _ = llm_from_adapter(adapter)
                options.extra_body.clear()

    run_with_timeout(scenario())


def test_gemini_sends_the_extra_body_and_tools_its_fingerprint_identifies() -> None:
    sent: list[dict[str, object]] = []

    async def scenario() -> None:
        async with _recording_http_client(sent) as http_client:
            client = genai.Client(
                api_key="offline",
                vertexai=False,
                http_options=types.HttpOptions(httpx_async_client=http_client),
            )
            stop_sequences = ["END"]
            extra_body = {"generationConfig": {"stopSequences": stop_sequences}}
            store_names = ["fileSearchStores/A"]
            provider_executed_tools = [{"file_search": {"file_search_store_names": store_names}}]
            llm = llm_from_adapter(
                _adapter(client=client),
                extra_body=extra_body,
                provider_executed_tools=provider_executed_tools,
            )
            initial = llm.config_fingerprint()
            stop_sequences.append("STOP")
            store_names.append("fileSearchStores/B")
            assert llm.config_fingerprint() == initial
            assert llm.bind(extra_body=extra_body).config_fingerprint() != initial
            assert (
                llm.bind(provider_executed_tools=provider_executed_tools).config_fingerprint()
                != initial
            )
            rebound = llm.bind(
                extra_body=extra_body, provider_executed_tools=provider_executed_tools
            )

            assert (await llm.generate_one("hi")).output == "hey"
            assert (await rebound.generate_one("hi")).output == "hey"
            assert [body["generationConfig"] for body in sent] == [
                {"stopSequences": ["END"]},
                {"stopSequences": ["END", "STOP"]},
            ]
            assert [body["tools"] for body in sent] == [
                [{"fileSearch": {"file_search_store_names": ["fileSearchStores/A"]}}],
                [{"fileSearch": {"file_search_store_names": store_names}}],
            ]

    run_with_timeout(scenario())


def test_open_stream_sends_the_request_and_pulls_the_first_chunk() -> None:
    """open_stream sends the built request to its model and pulls the first chunk.

    A connection failure therefore raises from open_stream, and the stream still yields the pulled chunk first.
    """
    request = _built_request([UserMessage(content="hi")], _binding(temperature=0.5))
    sent: list[tuple[str, object]] = []

    def refuse(http_request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("no route", request=http_request)

    def serve(http_request: httpx2.Request) -> httpx2.Response:
        sent.append((http_request.url.path, json.loads(http_request.content)))
        return httpx2.Response(
            200, content=_TWO_CHUNK_SSE_BODY, headers={"content-type": "text/event-stream"}
        )

    async def open_refused() -> None:
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(refuse)) as http_client:
            with pytest.raises(httpx2.ConnectError):
                _ = await _text_bound_adapter(http_client).open_stream(request, request_count=0)

    async def served_items() -> list[StreamItem]:
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(serve)) as http_client:
            stream = await _text_bound_adapter(http_client).open_stream(request, request_count=0)
            return [item async for item in stream.items()]

    run_with_timeout(open_refused())
    assert run_with_timeout(served_items()) == ["he", "y"]
    assert sent == [
        (
            "/v1/models/gemini-3.5-flash:streamGenerateContent",
            {
                "contents": [{"parts": [{"text": "hi"}], "role": "user"}],
                "generationConfig": {"temperature": 0.5},
            },
        )
    ]


# --- conformance ---


def _executable_code_part() -> types.Part:
    """One code-execution part without another AssistantPart variant."""
    return types.Part(
        executable_code=types.ExecutableCode(code="print(1)", language=types.Language.PYTHON)
    )


def _reasoning_response(
    usage_metadata: types.GenerateContentResponseUsageMetadata | None,
) -> types.GenerateContentResponse:
    return _response(
        [
            types.Part(thought=True, text="check first", thought_signature=b"\x00\x01sig"),
            _executable_code_part(),
            types.Part(text="hello"),
        ],
        usage_metadata=usage_metadata,
    )


class TestGeminiGenerateContentConformance(PartWireConformance):
    @override
    def make_adapter(self) -> Adapter:
        return _adapter()

    @override
    def response_with_cache_writes(self) -> BaseModel:
        """Use reported token counters; Gemini billing records zero cache-write tokens."""
        return _reasoning_response(_usage_metadata())

    @override
    def response_without_usage(self) -> BaseModel:
        return _reasoning_response(None)

    @override
    def response_at_an_unpriced_tier(self) -> BaseModel:
        return _reasoning_response(
            _usage_metadata(traffic_type=types.TrafficType.PROVISIONED_THROUGHPUT)
        )

    @override
    def response_with_impossible_counters(self) -> BaseModel:
        return _reasoning_response(
            _usage_metadata(prompt_token_count=100, cached_content_token_count=200)
        )

    @override
    def response_with_text(self, text: str) -> BaseModel:
        return _response([types.Part(text=text)])

    @override
    def response_with_text_parts(self, texts: Sequence[str]) -> BaseModel:
        """Construct complete ordered parts, separately from streamed partial JSON.

        google-genai 3.0.0 yields chunks without complete text-part boundary events.
        The sources do not establish every constructed multi-part arrangement as provider output.
        Source: https://ai.google.dev/api/generate-content#Content
        Source: https://ai.google.dev/gemini-api/docs/structured-output#streaming
        """
        return _response([types.Part(text=text) for text in texts])

    @override
    def response_with_tool_call(self, text: str) -> BaseModel:
        """Construct text beside a function call, including schema-valid commentary.

        The provider documents pre-tool text without guaranteeing each constructed arrangement.
        Source: https://ai.google.dev/gemini-api/docs/function-calling
        """
        return _response([
            types.Part(text=text),
            types.Part(function_call=types.FunctionCall(name="lookup", args={})),
        ])

    @override
    def response_with_reasoning(self) -> BaseModel:
        return _reasoning_response(_usage_metadata())

    @override
    def response_with_raw_part(self) -> BaseModel:
        return _reasoning_response(_usage_metadata())

    @override
    def assistant_wire_parts(self, request_params: RequestParams) -> Sequence[object]:
        assert isinstance(request_params, _GeminiRequestParams)
        parts = request_params.contents[-1].parts
        assert parts is not None
        return [part.model_dump(mode="json", exclude_none=True) for part in parts]

    @override
    def streamed_and_whole(self) -> tuple[BaseModel, BaseModel]:
        """Return one response as assembled_response builds it and as a whole response.

        Assembly preserves terminal executable_code and merged text.
        """
        chunks = [
            _response([types.Part(text="Hel")], finish_reason=None),
            _response([types.Part(text="lo")], finish_reason=None),
            _response(
                [_executable_code_part()],
                finish_reason=types.FinishReason.STOP,
                usage_metadata=_usage_metadata(),
                grounding_metadata=types.GroundingMetadata(web_search_queries=["weather"]),
            ),
        ]
        whole = _response(
            [types.Part(text="Hello"), _executable_code_part()],
            usage_metadata=_usage_metadata(),
            grounding_metadata=types.GroundingMetadata(web_search_queries=["weather"]),
        )
        return assembled_response(chunks), whole

    @override
    def stream_without_its_terminal_event(self) -> AdapterStream:
        """Return a stream ending with neither a finish_reason nor a block_reason."""
        return _gemini_stream([_response([types.Part(text="he")], finish_reason=None)])

    @override
    def sdk_errors_and_request_failures(self) -> Mapping[Exception, RequestFailure]:
        """Combine the SDK's retry answer with expected neutral names, pauses, and waits."""
        return with_sdk_retry_decisions(
            {
                httpx2.ConnectError("no route"): terminal("unknown_exception"),
                _api_error(429, headers={"retry-after": "7"}): RequestFailure(
                    kind="provider_failed_terminally", pauses_quota=True, retry_after_seconds=7.0
                ),
                _api_error(429, retry_delay="32s"): RequestFailure(
                    kind="provider_failed_terminally", pauses_quota=True, retry_after_seconds=32.0
                ),
                _api_error(501): terminal("provider_failed_terminally"),
                _api_error(400): terminal("rejected"),
                _api_error(401): terminal("auth"),
                _api_error(302): terminal("unknown_exception"),
                errors.APIError(0, {"error": {"message": "provider text"}}): terminal(
                    "unknown_exception"
                ),
                ValueError("boom"): terminal("unknown_exception"),
            },
            _sdk_retries,
        )
