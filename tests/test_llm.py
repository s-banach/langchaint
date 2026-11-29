import asyncio
import logging
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Literal, assert_type, override

import pytest
from pydantic import BaseModel, field_serializer

from langchaint import (
    LLM,
    ZERO_USAGE,
    AbandonedStreamRecord,
    AllowedToolsChoice,
    AssistantMessage,
    CaptureTool,
    CutOffRequestRecord,
    DispatchHandled,
    DispatchInvalidToolArgs,
    DispatchOutcome,
    GenerationError,
    GenerationErrorKind,
    GenerationErrorRecord,
    GenerationOutcome,
    GenerationOutcomeRecord,
    PlainGeneration,
    PlainGenerationRecord,
    PydanticTool,
    SettledRequestRecord,
    SharedBackoff,
    StopReason,
    StreamItem,
    TextPart,
    ToolCall,
    ToolCallGeneration,
    ToolManager,
    ToolSchema,
    TransientErrorRecord,
    Usage,
    UserMessage,
    llm_from_adapter,
    read_generation_outcome_records,
)
from langchaint.adapter import (
    ContextWindowExceeded,
    EmptyAssistantMessage,
    FinishedResponse,
    ProviderFailedTerminally,
    ProviderFailedTransiently,
    RejectedMessages,
    RequestFailure,
    SchemaViolation,
    StreamProtocolError,
    TransientError,
    UnexpectedResponse,
    UnusableResponse,
)
from langchaint.common.observed_operation import ObservedOperation
from langchaint.concurrency.shared_backoff import _NEVER
from langchaint.embedding_requests import EmbeddingRequestRecord, EmbeddingRequestStart
from langchaint.generation._generate_many_records import _RecordLine, _ResumeHeader
from langchaint.generation.llm import WorkingTimeDeadline
from langchaint.generation.observer import GenerationStart
from langchaint.generation.streaming import StreamHandle
from tests.fake_adapter import (
    FAKE_TOOL_CALL,
    MAX_COMPLETION_TOKENS_EXCEEDED,
    REFUSAL,
    REJECTED_ASSISTANT_MESSAGE,
    USAGE,
    USAGE_STREAM,
    FakeAdapter,
    FakeBoundAdapter,
    FakeRawResponse,
    FakeRequestParams,
    FakeStream,
    HangsAfterFirstItemStream,
    RequestIdError,
    ScriptedResponse,
    TransientRequestIdError,
    as_fake_raw,
    assert_the_first_open_runs_alone,
    billed,
    fast_shared_backoff,
    finished_text_response,
)
from tests.helpers import (
    GENERATION_PATHS,
    TEST_TIMEOUT_SECONDS,
    GenerationPath,
    RaisingObserver,
    run_with_timeout,
    terminal,
    time_out_when,
    transient,
    yield_until,
)


def _settled_request_records(
    records: tuple[SettledRequestRecord | CutOffRequestRecord, ...],
) -> tuple[SettledRequestRecord, ...]:
    settled = tuple(record for record in records if record.kind == "settled")
    assert len(settled) == len(records)
    return settled


def _outputs(
    outcomes: Sequence[PlainGeneration[str] | GenerationError | GenerationOutcomeRecord[str]],
) -> list[str]:
    outputs: list[str] = []
    for outcome in outcomes:
        assert outcome.kind == "plain"
        outputs.append(outcome.output)
    return outputs


async def _generate_through(path: GenerationPath, llm: LLM[str]) -> PlainGeneration[str]:
    if path == "generate":
        generation = await llm.generate_one("hi")
    else:
        async with llm.stream_one("hi") as handle:
            generation = await handle.final()
    assert generation.kind == "plain"
    return generation


def _resume_header(resume_path: Path) -> _ResumeHeader:
    header_json, *_ = resume_path.read_bytes().split(b"\n")
    return _ResumeHeader.model_validate_json(header_json)


_UNEXPECTED_RESPONSE = UnexpectedResponse(
    error_text="anthropic returned stop_reason 'pause_turn'",
    assistant_message=REJECTED_ASSISTANT_MESSAGE,
)


_VALIDATION_ERROR_JSON = (
    '[{"type":"value_error","loc":["celsius"],'
    '"msg":"Value error, SENTINEL is not a temperature","input":"SENTINEL"}]'
)
"""Serialized pydantic validation errors with the rejected value in `msg`, as a caller's field validator can produce."""
_SCHEMA_VIOLATION = SchemaViolation(
    validation_error_json=_VALIDATION_ERROR_JSON,
    assistant_message=REJECTED_ASSISTANT_MESSAGE,
)
_EMPTY_ASSISTANT_MESSAGE = EmptyAssistantMessage(assistant_message=REJECTED_ASSISTANT_MESSAGE)
_CONTEXT_WINDOW_EXCEEDED = ContextWindowExceeded(assistant_message=REJECTED_ASSISTANT_MESSAGE)


_PROVIDER_FAILURE_REASON = "The server had an error while processing your request."

_PROVIDER_FAILED_TRANSIENTLY = ProviderFailedTransiently(
    error_text=_PROVIDER_FAILURE_REASON,
    pauses_quota=False,
    assistant_message=REJECTED_ASSISTANT_MESSAGE,
)
_PROVIDER_FAILED_TERMINALLY = ProviderFailedTerminally(
    error_text=_PROVIDER_FAILURE_REASON,
    assistant_message=REJECTED_ASSISTANT_MESSAGE,
)


class _FinalRaisesStream(FakeStream):
    @override
    async def final(self) -> BaseModel:
        """Create a fresh error so repeated calls can detect cached errors by identity."""
        raise RuntimeError("assembly failed")


class _ProtocolErrorStream(FakeStream):
    @override
    async def items(self) -> AsyncIterator[StreamItem]:
        raise StreamProtocolError("stream ended without a stop event")
        yield "unreachable"


class _UnnamedItemErrorStream(FakeStream):
    @override
    async def items(self) -> AsyncIterator[StreamItem]:
        raise ValueError("boom")
        yield "unreachable"


class _FailsAfterFirstItemStream(FakeStream):
    @override
    async def items(self) -> AsyncIterator[StreamItem]:
        yield "a"
        raise ValueError("dropped mid-stream")


class _FailsBeforeFirstItemStream(FakeStream):
    def _item_error(self) -> Exception:
        return TransientError("dropped before the first item")

    @override
    async def items(self) -> AsyncIterator[StreamItem]:
        raise self._item_error()
        yield "unreachable"


class _FailsWithARequestIdBeforeFirstItemStream(_FailsBeforeFirstItemStream):
    @override
    def _item_error(self) -> Exception:
        return RequestIdError("dropped before the first item", "req-from-items-error")


class _HangingStream(FakeStream):
    suspended = False

    @override
    async def items(self) -> AsyncIterator[StreamItem]:
        self.suspended = True
        await asyncio.Event().wait()
        yield "unreachable"


class _FailingCloseStream(FakeStream):
    @override
    async def close(self) -> None:
        self.closed = True
        raise OSError("connection reset while closing")


class _InterpretRaisesBoundAdapter(FakeBoundAdapter):
    @override
    def interpret(self, raw: BaseModel) -> FinishedResponse:
        raise RuntimeError("interpretation failed")


class _InterpretRaisesAdapter(FakeAdapter):
    _bound_adapter_class = _InterpretRaisesBoundAdapter


@pytest.mark.parametrize("max_requests", [True, False, 0, -1])
def test_construction_and_bind_reject_invalid_max_requests(max_requests: int) -> None:
    llm = llm_from_adapter(FakeAdapter(), shared_backoff=fast_shared_backoff())
    with pytest.raises(ValueError, match="max_requests"):
        _ = llm_from_adapter(FakeAdapter(), max_requests=max_requests)
    with pytest.raises(ValueError, match="max_requests"):
        _ = llm.bind(max_requests=max_requests)


def test_a_raise_from_interpret_leaves_the_response_and_its_billing_on_the_record() -> None:

    async def scenario() -> None:
        llm = llm_from_adapter(_InterpretRaisesAdapter(), shared_backoff=fast_shared_backoff())
        with pytest.raises(GenerationError) as unplaceable:
            await llm.generate_one([UserMessage(content="hi")])
        (record,) = _settled_request_records(unplaceable.value.request_history.records)
        (request_provider_data,) = unplaceable.value.request_provider_data
        assert isinstance(request_provider_data.raw, FakeRawResponse)
        assert record.usage == USAGE
        assert record.assistant_message is None
        assert record.error is None
        assert isinstance(unplaceable.value.__cause__, RuntimeError)

    run_with_timeout(scenario())


def test_a_stream_interpret_failure_raises_a_generation_error_with_the_response() -> None:

    async def scenario() -> None:
        stream = FakeStream()
        llm = llm_from_adapter(
            _InterpretRaisesAdapter(stream=stream), shared_backoff=fast_shared_backoff()
        )
        async with llm.stream_one([UserMessage(content="hi")]) as handle:
            with pytest.raises(GenerationError, match="interpretation failed") as raised:
                await handle.final()
        assert raised.value.record.kind == "unknown_exception_error"
        (record,) = _settled_request_records(raised.value.request_history.records)
        (request_provider_data,) = raised.value.request_provider_data
        assert request_provider_data.raw is stream.raw
        assert record.usage == USAGE_STREAM
        assert record.assistant_message is None
        assert record.error is None
        assert handle.abandoned is None

    run_with_timeout(scenario())


def test_retry_recovers_after_a_transient_failure() -> None:

    async def scenario() -> None:
        adapter = FakeAdapter(scripted_requests=[TransientError("boom")])
        llm = llm_from_adapter(adapter, shared_backoff=fast_shared_backoff(), system_prompt="s")
        generation = await llm.generate_one([UserMessage(content="hi")])
        assert generation.output == "ok"
        assert generation.request_history.model == "fake-model"
        assert generation.request_history.provider_name == "fake"
        assert adapter.bound_adapters[0].open_count == 2
        failed, succeeded = generation.request_records
        assert generation.kept_request is succeeded
        assert str(failed.error) == "boom"
        assert failed.assistant_message is None
        assert (failed.model_served, failed.response_id, failed.request_id) == (None, None, None)
        assert succeeded.error is None
        assert succeeded.assistant_message == finished_text_response("ok").assistant_message
        assert succeeded.model_served == "fake-model-served"
        assert succeeded.response_id == as_fake_raw(generation.raw).id
        assert succeeded.request_id == f"req-{as_fake_raw(generation.raw).id}"
        (succeeding_raw,) = adapter.bound_adapters[0].final_raws
        assert generation.raw is succeeding_raw
        assert failed.started_after_seconds + failed.elapsed_seconds <= (
            succeeded.started_after_seconds
        )
        records_span = (
            succeeded.started_after_seconds
            + succeeded.elapsed_seconds
            - failed.started_after_seconds
        )
        assert generation.request_history.elapsed_seconds >= records_span

    run_with_timeout(scenario())


@pytest.mark.parametrize("path", GENERATION_PATHS)
def test_an_input_builds_request_params_once_and_sends_them_once_per_request(
    path: GenerationPath,
) -> None:
    async def scenario() -> None:
        adapter = FakeAdapter(
            scripted_requests=[TransientError("boom"), TransientError("boom again")]
        )
        llm = llm_from_adapter(adapter, shared_backoff=fast_shared_backoff())
        await _generate_through(path, llm)
        bound_adapter = adapter.bound_adapters[0]
        assert (bound_adapter.build_count, bound_adapter.open_count) == (1, 3)

    run_with_timeout(scenario())


def test_a_failed_request_records_the_request_id_off_its_error() -> None:

    async def scenario() -> None:
        adapter = FakeAdapter(
            scripted_requests=[
                RequestIdError("boom", "req-from-error"),
                TransientError("boom again"),
            ],
            request_failure=transient(pauses_quota=False),
        )
        llm = llm_from_adapter(adapter, shared_backoff=fast_shared_backoff())
        generation = await llm.generate_one([UserMessage(content="hi")])
        named, unnamed, succeeded = generation.request_records
        assert named.request_id == "req-from-error"
        assert named.response_id is None
        assert unnamed.request_id is None
        assert succeeded.request_id == f"req-{as_fake_raw(generation.raw).id}"

    run_with_timeout(scenario())


@pytest.mark.parametrize("path", GENERATION_PATHS)
def test_an_adapter_raised_transient_error_still_names_its_request(path: GenerationPath) -> None:
    async def scenario() -> None:
        adapter = FakeAdapter(
            scripted_requests=[TransientRequestIdError("boom", "req-from-transient")]
        )
        llm = llm_from_adapter(adapter, shared_backoff=fast_shared_backoff())
        generation = await _generate_through(path, llm)
        assert generation.request_records[0].request_id == "req-from-transient"

    run_with_timeout(scenario())


@pytest.mark.parametrize("path", GENERATION_PATHS)
def test_retry_exhaustion_raises_ordered_failure(path: GenerationPath) -> None:

    async def scenario() -> None:
        last_error = TransientError("e2")
        adapter = FakeAdapter(scripted_requests=[TransientError("e1"), last_error])
        llm = llm_from_adapter(
            adapter,
            shared_backoff=fast_shared_backoff(),
            max_requests=2,
        )
        with pytest.raises(GenerationError) as exhausted:
            await _generate_through(path, llm)
        failure = exhausted.value
        assert failure.__cause__ is last_error
        assert failure.record.kind == "retries_exhausted_error"
        assert [str(error) for error in failure.request_history.errors_from_requests] == [
            "e1",
            "e2",
        ]
        assert failure.error_text == "request 1: e1\nrequest 2: e2"
        assert len(failure.request_history.records) == 2
        assert failure.request_history.model == adapter.model
        assert failure.request_history.provider_name == adapter.provider_name

    run_with_timeout(scenario())


def test_request_record_bracket_excludes_the_backoff_sleep() -> None:
    """The 0.02-second retry wait exceeds the 0.001-second private ceiling."""

    async def scenario() -> None:
        adapter = FakeAdapter(scripted_requests=[TransientError("boom", retry_after_seconds=0.02)])
        llm = llm_from_adapter(
            adapter,
            shared_backoff=fast_shared_backoff(max_wait_seconds=1.0),
            max_requests=2,
        )
        generation = await llm.generate_one([UserMessage(content="hi")])
        failed, succeeded = generation.request_records
        assert failed.elapsed_seconds < 0.02
        backoff_gap = succeeded.started_after_seconds - (
            failed.started_after_seconds + failed.elapsed_seconds
        )
        assert backoff_gap >= 0.02
        assert generation.request_history.elapsed_seconds >= 0.02

    run_with_timeout(scenario())


@pytest.mark.parametrize("path", GENERATION_PATHS)
def test_build_request_rejecting_messages_fails_the_input_with_nothing_sent(
    path: GenerationPath,
) -> None:

    async def scenario() -> None:
        adapter = FakeAdapter(
            rejected_messages=[RejectedMessages(error_text="nope")],
            request_failure=transient(pauses_quota=False),
        )
        llm = llm_from_adapter(adapter, shared_backoff=fast_shared_backoff())
        with pytest.raises(GenerationError) as rejected:
            await _generate_through(path, llm)
        assert adapter.bound_adapters[0].open_count == 0
        assert rejected.value.request_params is None
        assert rejected.value.record.kind == "rejected_error"
        assert rejected.value.record.error_text == "nope"
        assert rejected.value.error_text == "nope"
        assert rejected.value.request_history.model == adapter.model
        assert rejected.value.request_history.provider_name == adapter.provider_name
        assert rejected.value.request_history.records == ()
        assert rejected.value.raw is None
        assert rejected.value.usage == ZERO_USAGE

    run_with_timeout(scenario())


def test_rejection_after_transient_requests_carries_their_records() -> None:

    async def scenario() -> None:
        adapter = FakeAdapter(
            scripted_requests=[
                billed(_PROVIDER_FAILED_TRANSIENTLY),
                ValueError("bad request"),
            ],
            request_failure=terminal("rejected"),
        )
        llm = llm_from_adapter(adapter, shared_backoff=fast_shared_backoff())
        with pytest.raises(GenerationError) as rejected:
            await llm.generate_one([UserMessage(content="hi")])
        billed_record, rejected_record = _settled_request_records(
            rejected.value.request_history.records
        )
        assert billed_record.usage.cost_in_usd == 0.25
        assert rejected_record.error is None
        assert rejected_record.usage == ZERO_USAGE
        assert rejected.value.raw is None
        assert isinstance(rejected.value.__cause__, ValueError)
        assert isinstance(rejected.value.request_params, FakeRequestParams)
        assert rejected.value.request_params.messages == (UserMessage(content="hi"),)

    run_with_timeout(scenario())


@pytest.mark.parametrize(
    ("outcome", "kind", "stop_reason", "error_text"),
    [
        (REFUSAL, "refusal_error", "refusal", ""),
        (
            MAX_COMPLETION_TOKENS_EXCEEDED,
            "max_completion_tokens_exceeded_error",
            "max_completion_tokens",
            "",
        ),
        (_EMPTY_ASSISTANT_MESSAGE, "empty_assistant_message_error", "stop", ""),
        (_CONTEXT_WINDOW_EXCEEDED, "context_window_exceeded_error", "context_window_exceeded", ""),
        (_SCHEMA_VIOLATION, "schema_violation_error", "stop", ""),
        (
            _UNEXPECTED_RESPONSE,
            "unexpected_response_error",
            None,
            _UNEXPECTED_RESPONSE.error_text,
        ),
        (
            _PROVIDER_FAILED_TERMINALLY,
            "provider_failed_terminally_error",
            None,
            _PROVIDER_FAILURE_REASON,
        ),
    ],
    ids=[
        "refusal",
        "max_completion_tokens_exceeded",
        "empty_assistant_message",
        "context_window_exceeded",
        "schema_violation",
        "unexpected_response",
        "provider_failed_terminally",
    ],
)
@pytest.mark.parametrize("path", GENERATION_PATHS)
def test_a_terminal_outcome_raises_without_retry(
    path: GenerationPath,
    outcome: UnusableResponse,
    kind: GenerationErrorKind,
    stop_reason: StopReason | None,
    error_text: str,
) -> None:

    async def scenario() -> None:
        stream = FakeStream(interpretation=outcome)
        adapter = FakeAdapter(stream=stream)
        llm = llm_from_adapter(adapter, shared_backoff=fast_shared_backoff())
        with pytest.raises(GenerationError) as caught:
            await _generate_through(path, llm)
        assert adapter.bound_adapters[0].open_count == 1
        failure = caught.value
        assert failure.record.kind == kind
        assert failure.stop_reason == stop_reason
        assert failure.error_text == error_text
        assert failure.usage.cost_in_usd == 0.25
        (record,) = _settled_request_records(failure.request_history.records)
        assert record.error is None
        assert record.assistant_message == REJECTED_ASSISTANT_MESSAGE
        assert failure.raw is stream.raw
        if failure.record.kind == "schema_violation_error":
            assert failure.record.validation_error_json == _VALIDATION_ERROR_JSON

    run_with_timeout(scenario())


def test_provider_failed_transiently_is_retried_and_keeps_its_billing() -> None:

    async def scenario() -> None:
        adapter = FakeAdapter(scripted_requests=[billed(_PROVIDER_FAILED_TRANSIENTLY)])
        llm = llm_from_adapter(adapter, shared_backoff=fast_shared_backoff())
        generation = await llm.generate_one([UserMessage(content="hi")])
        assert adapter.bound_adapters[0].open_count == 2
        rejected, succeeded = generation.request_records
        assert isinstance(rejected.error, TransientErrorRecord)
        assert str(rejected.error) == _PROVIDER_FAILURE_REASON
        assert rejected.usage.cost_in_usd == 0.25
        assert rejected.assistant_message == REJECTED_ASSISTANT_MESSAGE
        assert succeeded.error is None

    run_with_timeout(scenario())


def test_provider_failed_transiently_with_pauses_quota_pauses_admission() -> None:

    async def scenario() -> None:
        shared_backoff = fast_shared_backoff()
        adapter = FakeAdapter(
            scripted_requests=[
                billed(
                    ProviderFailedTransiently(
                        error_text="Rate limit reached for gpt-5.6",
                        pauses_quota=True,
                        assistant_message=REJECTED_ASSISTANT_MESSAGE,
                    )
                )
            ]
        )
        llm = llm_from_adapter(
            adapter,
            shared_backoff=shared_backoff,
            max_requests=1,
        )
        with pytest.raises(GenerationError) as exhausted:
            await llm.generate_one([UserMessage(content="hi")])
        (record,) = _settled_request_records(exhausted.value.request_history.records)
        assert isinstance(record.error, TransientErrorRecord)
        assert record.error.pauses_quota
        # Only a pausing RequestFailure moves _pause_until off the sentinel, so this is the flag arriving.
        assert shared_backoff._pause_until != _NEVER

    run_with_timeout(scenario())


@pytest.mark.parametrize(
    ("request_failure", "kind", "records_request"),
    [
        (terminal("rejected"), "rejected_error", True),
        (terminal("provider_failed_terminally"), "provider_failed_terminally_error", True),
        (terminal("auth"), "auth_error", True),
        (terminal("unknown_exception"), "unknown_exception_error", False),
    ],
    ids=["rejected", "provider_failed_terminally", "auth", "unknown_exception"],
)
@pytest.mark.parametrize("path", GENERATION_PATHS)
def test_an_exception_placed_terminal_fails_the_item_without_retry(
    path: GenerationPath,
    request_failure: RequestFailure,
    kind: GenerationErrorKind,
    *,
    records_request: bool,
) -> None:

    async def scenario() -> None:
        adapter = FakeAdapter(
            scripted_requests=[ValueError("boom")],
            request_failure=request_failure,
        )
        llm = llm_from_adapter(adapter, shared_backoff=fast_shared_backoff())
        with pytest.raises(GenerationError) as raised:
            await _generate_through(path, llm)
        assert adapter.bound_adapters[0].open_count == 1
        failure = raised.value
        assert failure.record.kind == kind
        assert isinstance(failure.__cause__, ValueError)
        assert failure.error_text == "boom"
        assert failure.request_history.model == adapter.model
        assert failure.request_history.provider_name == adapter.provider_name
        assert failure.usage == ZERO_USAGE
        records = _settled_request_records(failure.request_history.records)
        assert [record.error for record in records] == ([None] if records_request else [])
        assert [request_record.raw for request_record in failure.request_provider_data] == (
            [None] if records_request else []
        )

    run_with_timeout(scenario())


def test_a_mid_drain_failure_records_reported_billing_and_request_id() -> None:

    async def scenario() -> None:
        stream = _FailsAfterFirstItemStream()
        stream._usage_reported = USAGE_STREAM
        adapter = FakeAdapter(stream=stream, request_failure=transient(pauses_quota=False))
        llm = llm_from_adapter(
            adapter,
            shared_backoff=fast_shared_backoff(),
            max_requests=1,
        )
        with pytest.raises(GenerationError) as exhausted:
            await llm.generate_one([UserMessage(content="hi")])
        (record,) = _settled_request_records(exhausted.value.request_history.records)
        assert record.usage == USAGE_STREAM
        assert record.request_id == "req-fake-stream"
        assert stream.closed

    run_with_timeout(scenario())


def test_a_deadline_expiring_mid_drain_reports_the_streams_in_flight_billing() -> None:

    async def scenario() -> None:
        stream = HangsAfterFirstItemStream()
        stream._usage_reported = USAGE_STREAM
        llm = llm_from_adapter(FakeAdapter(stream=stream), shared_backoff=fast_shared_backoff())
        with pytest.raises(GenerationError) as raised:
            await llm.generate_one([UserMessage(content="hi")], timeout_seconds=0.02)
        timed_out = raised.value
        (cut_off,) = timed_out.request_history.records
        assert cut_off.kind == "cut_off"
        assert cut_off.billing is not None
        assert cut_off.billing.usage == USAGE_STREAM
        assert timed_out.usage == USAGE_STREAM
        assert stream.closed

    run_with_timeout(scenario())


def test_a_settled_requests_billing_is_counted_once_after_a_later_deadline_cut() -> None:

    async def scenario() -> None:
        stream = _FailsAfterFirstItemStream()
        stream._usage_reported = USAGE_STREAM
        adapter = FakeAdapter(
            stream=stream, request_failure=transient(pauses_quota=False), hang_from_open=2
        )
        llm = llm_from_adapter(adapter, shared_backoff=fast_shared_backoff())
        with pytest.raises(GenerationError) as raised:
            await llm.generate_one([UserMessage(content="hi")], timeout_seconds=0.02)
        timed_out = raised.value
        record, cut_off = timed_out.request_history.records
        assert record.usage == USAGE_STREAM
        assert cut_off.kind == "cut_off"
        assert cut_off.billing is None
        assert timed_out.usage == USAGE_STREAM

    run_with_timeout(scenario())


@pytest.mark.parametrize("path", GENERATION_PATHS)
def test_a_request_records_the_adapter_stream_request_id(path: GenerationPath) -> None:

    async def scenario() -> None:
        stream = FakeStream()
        stream.raw = FakeRawResponse(id="fake-final", request_id="req-from-assembled")
        llm = llm_from_adapter(FakeAdapter(stream=stream), shared_backoff=fast_shared_backoff())
        response = await _generate_through(path, llm)
        (record,) = response.request_records
        assert record.request_id == "req-fake-stream"

    run_with_timeout(scenario())


def test_a_close_that_raises_does_not_displace_a_generation() -> None:

    async def scenario() -> None:
        stream = _FailingCloseStream()
        llm = llm_from_adapter(FakeAdapter(stream=stream), shared_backoff=fast_shared_backoff())
        generation = await llm.generate_one([UserMessage(content="hi")])
        assert generation.output == "ab"
        assert stream.closed

    run_with_timeout(scenario())


def test_a_mid_drain_exception_nobody_can_place_still_records_the_request() -> None:

    async def scenario() -> None:
        stream = _UnnamedItemErrorStream()
        llm = llm_from_adapter(FakeAdapter(stream=stream), shared_backoff=fast_shared_backoff())
        with pytest.raises(GenerationError) as unplaceable:
            await llm.generate_one([UserMessage(content="hi")])
        (record,) = _settled_request_records(unplaceable.value.request_history.records)
        assert record.usage == ZERO_USAGE
        assert record.request_id == "req-fake-stream"
        assert stream.closed

    run_with_timeout(scenario())


class _Answer(BaseModel):
    value: int


class _OtherAnswer(BaseModel):
    value: str


class _NonRoundTrippableAnswer(BaseModel):
    value: int

    @field_serializer("value")
    def _serialize_value(self, value: int) -> str:
        return f"#{value}"


class _UnschematizableAnswer(BaseModel):
    callback: Callable[[], None]


class _MutableSchemaAnswer(BaseModel):
    value: int


class _OtherFakeAdapter(FakeAdapter):
    pass


def _capture_tool(name: str = "capture") -> CaptureTool[_Answer]:
    return CaptureTool(
        name=name,
        description="Capture one value.",
        args_model=_Answer,
    )


class _SchemaOnceTool:
    def __init__(self) -> None:
        self._tool = _capture_tool("schema_once")
        self.schema_calls = 0

    @property
    def name(self) -> str:
        return self._tool.name

    def schema(self) -> ToolSchema:
        self.schema_calls += 1
        if self.schema_calls > 1:
            raise AssertionError("Tool.schema() was called more than once")
        return self._tool.schema()

    async def dispatch(
        self, tool_call: ToolCall
    ) -> DispatchHandled[_Answer] | DispatchInvalidToolArgs:
        return await self._tool.dispatch(tool_call)


def test_allowed_tools_choice_requires_a_name() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        _ = AllowedToolsChoice(mode="auto", tool_names=())


def test_allowed_tools_choice_rejects_an_unbound_name_before_adapter_binding() -> None:
    adapter = FakeAdapter()
    with pytest.raises(ValueError, match="missing"):
        _ = llm_from_adapter(
            adapter,
            tools=[_capture_tool("present")],
            tool_choice=AllowedToolsChoice(mode="auto", tool_names=("missing",)),
        )
    assert adapter.bound_adapters == []


def test_bind_reuses_tool_schemas_when_tools_are_unchanged() -> None:
    tool = _SchemaOnceTool()
    llm = llm_from_adapter(FakeAdapter(), tools=[tool])
    replacement_llm = llm.bind(
        tool_choice=AllowedToolsChoice(mode="required", tool_names=(tool.name,))
    )
    assert tool.schema_calls == 1
    assert replacement_llm.tool_manager is llm.tool_manager
    assert replacement_llm.binding.tool_schemas == llm.binding.tool_schemas


def test_tools_construct_or_preserve_the_bound_tool_manager() -> None:
    tool = _capture_tool()
    llm = llm_from_adapter(FakeAdapter(), tools=[tool])
    assert isinstance(llm.tool_manager, ToolManager)
    assert llm.tool_manager.schemas() == (tool.schema(),)
    empty = llm_from_adapter(FakeAdapter(), tools=[])
    assert isinstance(empty.tool_manager, ToolManager)
    assert empty.tool_manager.schemas() == ()
    tool_manager = ToolManager([tool])
    assert llm_from_adapter(FakeAdapter(), tools=tool_manager).tool_manager is tool_manager


def test_duplicate_tool_names_fail_before_construction_and_bind_reach_adapter() -> None:
    adapter = FakeAdapter()
    duplicate = _capture_tool()
    with pytest.raises(ValueError, match="duplicate tool name"):
        _ = llm_from_adapter(adapter, tools=[duplicate, duplicate])
    assert adapter.bound_adapters == []
    llm = llm_from_adapter(adapter)
    with pytest.raises(ValueError, match="duplicate tool name"):
        _ = llm.bind(tools=[duplicate, duplicate])
    assert len(adapter.bound_adapters) == 1


def test_bind_tools_replace_the_manager_and_none_removes_it() -> None:
    original = _capture_tool("original")
    replacement = _capture_tool("replacement")
    llm = llm_from_adapter(FakeAdapter(), tools=[original])
    replacement_llm = llm.bind(tools=[replacement])
    assert replacement_llm.tool_manager is not llm.tool_manager
    assert replacement_llm.tool_manager.schemas() == (replacement.schema(),)
    assert replacement_llm.bind(tools=None).tool_manager is None
    tool_manager = ToolManager([replacement])
    assert llm.bind(tools=tool_manager).tool_manager is tool_manager


class _Label(str):
    """A `str` subclass, which the `type[str]` annotation of `response_format` accepts."""

    __slots__ = ()


def test_construction_and_bind_reject_a_str_subclass_response_format() -> None:
    llm = llm_from_adapter(FakeAdapter())
    with pytest.raises(TypeError, match="response_format must be str"):
        _ = llm_from_adapter(FakeAdapter(), response_format=_Label)
    with pytest.raises(TypeError, match="response_format must be str"):
        _ = llm.bind(response_format=_Label)


def test_bind_response_format_selects_and_rebuilds_the_adapter_route() -> None:
    adapter = FakeAdapter()
    llm = llm_from_adapter(adapter)
    assert len(adapter.bound_adapters) == 1
    assert adapter.structured_bind_count == 0
    structured_llm = llm.bind(response_format=_Answer)
    assert structured_llm.response_format is _Answer
    assert adapter.structured_bind_count == 1
    rebuilt_llm = structured_llm.bind(system_prompt="Answer precisely.")
    assert rebuilt_llm.response_format is _Answer
    assert adapter.structured_bind_count == 2
    text_llm = rebuilt_llm.bind(response_format=str)
    assert text_llm.response_format is str
    assert len(adapter.bound_adapters) == 2
    assert adapter.structured_bind_count == 2


async def _pin_request_method_return_types(llm: LLM, tool_manager: ToolManager) -> None:
    """Let pyrefly check return types without running requests."""
    structured_with_tools = llm.bind(response_format=_Answer, tools=tool_manager)
    assert_type(
        await structured_with_tools.generate_one("hi"),
        PlainGeneration[_Answer] | ToolCallGeneration,
    )
    assert_type(
        structured_with_tools.stream_one("hi"),
        StreamHandle[_Answer, ToolCallGeneration],
    )
    assert_type(
        await structured_with_tools.generate_many_records(
            ["hi"], resume_path=Path("records.jsonl")
        ),
        list[GenerationOutcomeRecord[_Answer]],
    )
    structured = llm.bind(response_format=_Answer)
    assert_type(await structured.generate_one("hi"), PlainGeneration[_Answer])
    assert_type(
        await structured.generate_many_records(["hi"], resume_path=Path("records.jsonl")),
        list[PlainGenerationRecord[_Answer] | GenerationErrorRecord],
    )
    text_with_tools = llm.bind(tools=tool_manager)
    assert_type(
        await text_with_tools.generate_one("hi"),
        PlainGeneration[str] | ToolCallGeneration,
    )
    assert_type(
        await text_with_tools.generate_many_records(["hi"], resume_path=Path("records.jsonl")),
        list[GenerationOutcomeRecord[str]],
    )
    assert_type(text_with_tools.stream_one("hi"), StreamHandle[str, ToolCallGeneration])
    async with structured.stream_one("hi") as stream_without_tools:
        async for item in stream_without_tools:
            assert_type(item, StreamItem)


_TOOL_CALL_RESPONSE = FinishedResponse(
    assistant_message=AssistantMessage(content=(FAKE_TOOL_CALL,)),
    stop_reason="tool_call",
    cannot_continue=None,
)

_STRUCTURED_TOOL_CALL_RESPONSE_WITH_COMMENTARY = FinishedResponse(
    assistant_message=AssistantMessage(content=(TextPart(text='{"value":7}'), FAKE_TOOL_CALL)),
    stop_reason="tool_call",
    cannot_continue=None,
)

_STRUCTURED_FINAL_RESPONSE = FinishedResponse(
    assistant_message=AssistantMessage(content=(TextPart(text='{"value":7}'),)),
    stop_reason="stop",
    cannot_continue=None,
)


def _structured_tool_llm(
    finished_response: FinishedResponse,
) -> LLM[_Answer, ToolManager]:
    return llm_from_adapter(
        FakeAdapter(
            scripted_requests=[ScriptedResponse(interpretation=finished_response, usage=USAGE)]
        ),
        shared_backoff=fast_shared_backoff(),
        response_format=_Answer,
        tools=ToolManager([]),
    )


@pytest.mark.parametrize(
    ("finished_response", "kind"),
    [
        (_STRUCTURED_FINAL_RESPONSE, "plain"),
        (_TOOL_CALL_RESPONSE, "tool_call"),
    ],
    ids=["plain", "tool_call"],
)
def test_structured_tool_bound_generate_one_splits_on_tool_calls(
    finished_response: FinishedResponse, kind: str
) -> None:

    async def scenario() -> None:
        result = await _structured_tool_llm(finished_response).generate_one("hi")
        assert result.kind == kind
        assert result.assistant_message is finished_response.assistant_message
        if result.kind == "plain":
            assert result.output == _Answer(value=7)

    run_with_timeout(scenario())


@pytest.mark.parametrize(
    ("finished_response", "kind"),
    [
        (_STRUCTURED_FINAL_RESPONSE, "plain"),
        (_TOOL_CALL_RESPONSE, "tool_call"),
        (_STRUCTURED_TOOL_CALL_RESPONSE_WITH_COMMENTARY, "tool_call"),
    ],
    ids=["plain", "tool_call", "tool_call_with_commentary"],
)
def test_generate_many_records_restores_a_structured_record(
    tmp_path: Path, finished_response: FinishedResponse, kind: str
) -> None:

    async def scenario() -> None:
        llm = _structured_tool_llm(finished_response)
        structured_adapter = llm._bound_adapter
        assert isinstance(structured_adapter, FakeBoundAdapter)
        resume_path = tmp_path / "records.jsonl"
        generated = await llm.generate_many_records(["hi"], resume_path=resume_path)
        restored = await llm.generate_many_records(["hi"], resume_path=resume_path)
        (generated_record,) = generated
        (restored_record,) = restored
        assert generated_record.kind == kind
        assert restored_record.kind == kind
        assert restored_record.assistant_message == finished_response.assistant_message
        if restored_record.kind == "plain":
            assert restored_record.output == _Answer(value=7)
        assert structured_adapter.open_count == 1

    run_with_timeout(scenario())


def test_generate_many_records_validates_a_record_line_before_appending_it(
    tmp_path: Path,
) -> None:
    resume_path = tmp_path / "records.jsonl"

    async def scenario() -> None:
        finished_response = FinishedResponse(
            assistant_message=AssistantMessage(content=(TextPart(text='{"value":1}'),)),
            stop_reason="stop",
            cannot_continue=None,
        )
        llm = llm_from_adapter(
            FakeAdapter(
                scripted_requests=[ScriptedResponse(interpretation=finished_response, usage=USAGE)]
            ),
            response_format=_NonRoundTrippableAnswer,
        )
        with pytest.raises(ValueError, match="Input should be a valid integer"):
            await llm.generate_many_records(["hi"], resume_path=resume_path)
        header_json, record_lines_json = resume_path.read_bytes().split(b"\n", 1)
        assert _ResumeHeader.model_validate_json(header_json).input_fingerprints
        assert record_lines_json == b""

    run_with_timeout(scenario())


def test_tool_calls_without_a_tool_manager_raise_an_unexpected_response_error() -> None:

    async def scenario() -> None:
        llm = llm_from_adapter(
            FakeAdapter(
                scripted_requests=[
                    ScriptedResponse(interpretation=_TOOL_CALL_RESPONSE, usage=USAGE)
                ]
            ),
            shared_backoff=fast_shared_backoff(),
        )
        with pytest.raises(GenerationError) as escaped:
            await llm.generate_one("hi")
        assert escaped.value.kind == "unexpected_response_error"
        assert "ToolManager" in escaped.value.error_text

    run_with_timeout(scenario())


def test_structured_tool_bound_stream_final_returns_a_tool_call_generation() -> None:

    async def scenario() -> None:
        llm = _structured_tool_llm(_TOOL_CALL_RESPONSE)
        async with llm.stream_one("hi") as handle:
            result = await handle.final()
        assert result.kind == "tool_call"
        assert result.tool_calls == (FAKE_TOOL_CALL,)

    run_with_timeout(scenario())


@pytest.mark.parametrize("default_value", [False, True])
def test_bind_resolves_automatic_cache_breakpoints(*, default_value: bool) -> None:
    llm = llm_from_adapter(FakeAdapter(automatic_cache_breakpoints_default=default_value))
    override_value = not default_value
    assert llm.binding.automatic_cache_breakpoints is default_value
    llm = llm.bind(automatic_cache_breakpoints=override_value)
    assert llm.binding.automatic_cache_breakpoints is override_value
    assert llm.bind().binding.automatic_cache_breakpoints is override_value
    assert (
        llm.bind(automatic_cache_breakpoints=None).binding.automatic_cache_breakpoints
        is default_value
    )


def test_bind_inherits_its_own_copy_of_extra_body() -> None:
    values = ["first"]
    llm = llm_from_adapter(FakeAdapter(), extra_body={"values": values})
    values.append("second")
    exposed = llm.binding.extra_body
    assert exposed is not None
    assert isinstance(exposed["values"], list)
    exposed["values"].clear()
    assert llm.binding.extra_body == {"values": ["first"]}
    assert llm.bind(system_prompt="s").binding.extra_body == {"values": ["first"]}
    assert llm.bind(extra_body={"values": values}).binding.extra_body == {"values": values}
    assert llm.bind(extra_body=None).binding.extra_body is None


def test_binding_captures_values_computed_by_a_mapping() -> None:
    keys = tuple(str(index) for index in range(100))

    class Fields(Mapping[str, object]):
        @override
        def __getitem__(self, key: str) -> object:
            return MappingProxyType({"id": key})

        @override
        def __iter__(self) -> Iterator[str]:
            return iter(keys)

        @override
        def __len__(self) -> int:
            return len(keys)

    llm = llm_from_adapter(FakeAdapter(), extra_body=Fields())
    assert llm.binding.extra_body == {key: {"id": key} for key in keys}


def test_config_fingerprint_ignores_mapping_insertion_order() -> None:
    first = llm_from_adapter(FakeAdapter(), extra_body={"alpha": 1, "beta": 2})
    second = llm_from_adapter(FakeAdapter(), extra_body={"beta": 2, "alpha": 1})
    assert first.config_fingerprint() == second.config_fingerprint()


def test_config_fingerprint_uses_json_object_keys() -> None:
    objects = ({2: "a", 11: "b"}, {"2": "a", "11": "b"}, {2: "a", "11": "b"})
    fingerprints = {
        llm_from_adapter(FakeAdapter(), extra_body={"example": value}).config_fingerprint()
        for value in objects
    }
    assert len(fingerprints) == 1


def test_config_fingerprint_rejects_colliding_json_object_keys() -> None:
    class _IntKey(int, Enum):
        ONE = 1

    for example in ({1: "a", "1": "b"}, {_IntKey.ONE: "a", "1": "b"}):
        llm = llm_from_adapter(FakeAdapter(), extra_body={"example": example})
        with pytest.raises(TypeError, match="duplicate JSON object key"):
            _ = llm.config_fingerprint()


def test_config_fingerprint_identifies_json_arrays_by_their_ordered_values() -> None:
    ordered = llm_from_adapter(FakeAdapter(), extra_body={"values": [1, 2]})
    reversed_order = llm_from_adapter(FakeAdapter(), extra_body={"values": [2, 1]})
    tuple_value = llm_from_adapter(FakeAdapter(), extra_body={"values": (1, 2)})
    assert ordered.config_fingerprint() != reversed_order.config_fingerprint()
    assert ordered.config_fingerprint() == tuple_value.config_fingerprint()


def test_config_fingerprint_tracks_adapter_model_provider_class_and_configuration() -> None:
    baseline_adapter = FakeAdapter()
    baseline = llm_from_adapter(baseline_adapter)
    changed_model_adapter = FakeAdapter()
    changed_model_adapter.model = "other-model"
    changed_provider_adapter = FakeAdapter()
    changed_provider_adapter.provider_name = "other-provider"
    assert (
        baseline.config_fingerprint()
        != llm_from_adapter(changed_model_adapter).config_fingerprint()
    )
    assert (
        baseline.config_fingerprint()
        != llm_from_adapter(changed_provider_adapter).config_fingerprint()
    )
    assert (
        baseline.config_fingerprint() != llm_from_adapter(_OtherFakeAdapter()).config_fingerprint()
    )


def test_config_fingerprint_uses_values_at_bind_time() -> None:
    extra_body: dict[str, object] = {"value": 1}
    adapter = FakeAdapter()
    llm = llm_from_adapter(adapter, extra_body=extra_body)
    initial = llm_from_adapter(FakeAdapter(), extra_body={"value": 1}).config_fingerprint()
    extra_body["value"] = 2
    adapter.model = "changed-model"
    adapter.provider_name = "changed-provider"
    assert llm.config_fingerprint() == initial
    assert llm.bind().config_fingerprint() != initial


def test_config_fingerprint_tracks_response_format_and_bind() -> None:
    text = llm_from_adapter(FakeAdapter())
    answer = llm_from_adapter(FakeAdapter(), response_format=_Answer)
    other_answer = llm_from_adapter(FakeAdapter(), response_format=_OtherAnswer)
    replacement_llm = answer.bind(system_prompt="changed")
    assert text.config_fingerprint() != answer.config_fingerprint()
    assert answer.config_fingerprint() != other_answer.config_fingerprint()
    assert answer.config_fingerprint() != replacement_llm.config_fingerprint()


def test_config_fingerprint_excludes_retry_admission_and_tool_functions() -> None:

    async def first_function(_args: _Answer) -> str:
        return "first"

    async def second_function(_args: _Answer) -> str:
        return "second"

    first_tool = PydanticTool(
        name="answer",
        description="Answer.",
        args_model=_Answer,
        function=first_function,
    )
    second_tool = PydanticTool(
        name="answer",
        description="Answer.",
        args_model=_Answer,
        function=second_function,
    )
    first = llm_from_adapter(
        FakeAdapter(), shared_backoff=fast_shared_backoff(), tools=[first_tool], max_requests=1
    )
    second = llm_from_adapter(
        FakeAdapter(), shared_backoff=fast_shared_backoff(), tools=[second_tool], max_requests=9
    )
    assert first.config_fingerprint() == second.config_fingerprint()


@pytest.mark.parametrize(
    "value",
    [object(), float("inf")],
)
def test_config_fingerprint_rejects_non_json_provider_values(value: object) -> None:
    llm = llm_from_adapter(FakeAdapter(), extra_body={"value": value})
    with pytest.raises(TypeError, match="prepared provider configuration"):
        _ = llm.config_fingerprint()


def test_config_fingerprint_rejects_a_container_cycle() -> None:
    cyclic: dict[str, object] = {}
    cyclic["self"] = cyclic
    llm = llm_from_adapter(FakeAdapter(), extra_body=cyclic)
    with pytest.raises(TypeError, match="Circular reference"):
        _ = llm.config_fingerprint()


def test_config_fingerprint_encodes_an_unpaired_surrogate() -> None:
    """ASCII JSON escaping gives every Python string a UTF-8 fingerprint input."""
    fingerprint = llm_from_adapter(
        FakeAdapter(), extra_body={"value": "\ud800"}
    ).config_fingerprint()
    assert fingerprint.startswith("sha256:")


def test_config_fingerprint_normalizes_a_response_schema_failure() -> None:
    llm = llm_from_adapter(FakeAdapter(), response_format=_UnschematizableAnswer)
    with pytest.raises(TypeError) as raised:
        _ = llm.config_fingerprint()
    assert str(raised.value).startswith(
        "response_format.model_json_schema() cannot be serialized deterministically:"
    )


def test_config_fingerprint_captures_the_response_schema_during_binding() -> None:
    first = llm_from_adapter(FakeAdapter(), response_format=_MutableSchemaAnswer)
    field = _MutableSchemaAnswer.model_fields["value"]
    field.annotation = str
    _ = _MutableSchemaAnswer.model_rebuild(force=True)
    try:
        second = llm_from_adapter(FakeAdapter(), response_format=_MutableSchemaAnswer)
        assert first.config_fingerprint() != second.config_fingerprint()
        assert first.bind().config_fingerprint() == second.config_fingerprint()
    finally:
        field.annotation = int
        _ = _MutableSchemaAnswer.model_rebuild(force=True)


def test_bind_keeps_replaces_and_removes_provider_executed_tools() -> None:
    first_tool = {"type": "web_search"}
    second_tool = {"type": "file_search", "vector_store_ids": ["vs_1"]}
    llm = llm_from_adapter(
        FakeAdapter(),
        provider_executed_tools=(first_tool,),
        max_requests=5,
    )
    assert llm.binding.provider_executed_tools == (first_tool,)
    assert llm.bind(system_prompt="s").binding.provider_executed_tools == (first_tool,)
    replaced = llm.bind(provider_executed_tools=(second_tool,))
    assert replaced.binding.provider_executed_tools == (second_tool,)
    assert replaced.max_requests == 5
    assert llm.bind(provider_executed_tools=()).binding.provider_executed_tools == ()


@pytest.mark.parametrize("warm_cache", [False, True])
def test_generate_many_raises_on_failure(*, warm_cache: bool) -> None:

    async def scenario() -> None:
        adapter = FakeAdapter(scripted_requests=[TransientError("x")], hang_from_open=2)
        llm = llm_from_adapter(adapter, shared_backoff=fast_shared_backoff(), max_requests=1)
        with pytest.raises(GenerationError) as failure:
            await llm.generate_many(["a", "b"], warm_cache=warm_cache)
        assert failure.value.record.kind == "retries_exhausted_error"
        if warm_cache:
            assert adapter.bound_adapters[0].open_count == 1

    run_with_timeout(scenario())


@pytest.mark.parametrize("warm_cache", [False, True])
def test_generate_many_returns_generations_in_input_order(*, warm_cache: bool) -> None:

    async def scenario() -> None:
        llm = llm_from_adapter(FakeAdapter(echo=True), shared_backoff=fast_shared_backoff())
        assert await llm.generate_many([], warm_cache=warm_cache) == []
        generations = await llm.generate_many(["a", "b"], warm_cache=warm_cache)
        assert [generation.output for generation in generations] == ["a", "b"]

    run_with_timeout(scenario())


def test_generate_many_records_aligns_a_failure_among_generations() -> None:

    async def scenario() -> None:
        """One permit keeps the scripted failure on the first input."""
        adapter = FakeAdapter(echo=True, scripted_requests=[TransientError("x")])
        shared_backoff = fast_shared_backoff(max_concurrent_requests=1)
        llm = llm_from_adapter(
            adapter,
            shared_backoff=shared_backoff,
            max_requests=1,
            extra_body={"opaque": object()},
        )
        assert await llm.generate_many_records([]) == []
        results = await llm.generate_many_records([
            [UserMessage(content="a")],
            [UserMessage(content="b")],
            [UserMessage(content="c")],
        ])
        first, second, third = results
        assert first.kind == "retries_exhausted_error"
        assert second.kind == "plain"
        assert second.output == "b"
        assert third.kind == "plain"
        assert third.output == "c"

    run_with_timeout(scenario())


def test_generate_many_records_persists_and_reuses_records_in_input_order(tmp_path: Path) -> None:

    async def scenario() -> None:
        resume_path = tmp_path / "records.jsonl"
        first_adapter = FakeAdapter(echo=True)
        first_llm = llm_from_adapter(first_adapter, shared_backoff=fast_shared_backoff())
        first_records = await first_llm.generate_many_records(["a", "b"], resume_path=resume_path)
        assert _outputs(first_records) == ["a", "b"]
        assert first_adapter.bound_adapters[0].open_count == 2

        resumed_adapter = FakeAdapter(echo=True)
        resumed_llm = llm_from_adapter(resumed_adapter, shared_backoff=fast_shared_backoff())
        resumed_records = await resumed_llm.generate_many_records(
            ["a", "b"], resume_path=resume_path
        )
        assert _outputs(resumed_records) == ["a", "b"]
        assert resumed_adapter.bound_adapters[0].open_count == 0

    run_with_timeout(scenario())


def test_read_generation_outcome_records_returns_saved_records_in_input_order(
    tmp_path: Path,
) -> None:
    adapter = FakeAdapter(
        scripted_requests=[billed(_STRUCTURED_FINAL_RESPONSE), TransientError("x")]
    )
    llm = llm_from_adapter(adapter, response_format=_Answer, max_requests=1)
    first, third = run_with_timeout(llm.generate_many_records(["a", "c"], warm_cache=True))
    resume_path = tmp_path / "records.jsonl"
    header = _ResumeHeader(
        config_fingerprint="config", input_ids=None, input_fingerprints=("a", "b", "c")
    )
    lines = (
        header.model_dump_json(),
        _RecordLine[_Answer](input_index=2, outcome_record=third).model_dump_json(),
        _RecordLine[_Answer](input_index=0, outcome_record=third).model_dump_json(),
        _RecordLine[_Answer](input_index=0, outcome_record=first).model_dump_json(),
    )
    resume_text = "\n".join(lines) + "\n{"
    _ = resume_path.write_text(resume_text)

    saved_first, saved_third = read_generation_outcome_records(
        resume_path, response_format=_Answer
    )
    assert saved_first.kind == "plain"
    assert saved_first.output == _Answer(value=7)
    assert saved_third.kind == "retries_exhausted_error"
    assert saved_third == third
    assert resume_path.read_text() == resume_text


def test_generate_many_records_uses_one_background_thread_for_resume_io(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    resume_path = tmp_path / "records.jsonl"
    original_resolve = Path.resolve
    original_replace = Path.replace
    original_open = Path.open
    first_append_started = threading.Event()
    release_first_append = threading.Event()
    resolve_thread_ids: list[int] = []
    write_thread_ids: list[int] = []

    def observed_resolve(path: Path, *, strict: bool = False) -> Path:
        if path == resume_path:
            resolve_thread_ids.append(threading.get_ident())
        return original_resolve(path, strict=strict)

    def observed_replace(path: Path, target: Path) -> Path:
        if target == resume_path:
            write_thread_ids.append(threading.get_ident())
        return original_replace(path, target)

    def observed_open(
        path: Path,
        mode: str = "r",
        buffering: int = -1,
        *,
        encoding: str | None = None,
        errors: str | None = None,
        newline: str | None = None,
    ) -> object:
        if path == resume_path and mode == "ab":
            write_thread_ids.append(threading.get_ident())
            if len(write_thread_ids) == 2:
                first_append_started.set()
                assert release_first_append.wait(timeout=5.0)
        return original_open(
            path, mode, buffering, encoding=encoding, errors=errors, newline=newline
        )

    monkeypatch.setattr(Path, "resolve", observed_resolve)
    monkeypatch.setattr(Path, "replace", observed_replace)
    monkeypatch.setattr(Path, "open", observed_open)

    async def scenario() -> None:
        event_loop_thread_id = threading.get_ident()
        adapter = FakeAdapter(echo=True)
        llm = llm_from_adapter(adapter, shared_backoff=fast_shared_backoff())
        task = asyncio.create_task(llm.generate_many_records(["a", "b"], resume_path=resume_path))
        assert await asyncio.to_thread(first_append_started.wait, 5.0)
        await yield_until(lambda: adapter.bound_adapters[0].open_count >= 2)
        assert not task.done()
        release_first_append.set()
        records = await task
        assert _outputs(records) == ["a", "b"]
        assert len(resolve_thread_ids) == 1
        assert len(write_thread_ids) == 3
        assert set(resolve_thread_ids) == set(write_thread_ids)
        assert resolve_thread_ids[0] != event_loop_thread_id

    run_with_timeout(scenario())


@pytest.mark.parametrize(
    ("adapter", "max_working_seconds_per_input", "kind"),
    [
        (
            FakeAdapter(echo=True, scripted_requests=[TransientError("try again")]),
            None,
            "retries_exhausted_error",
        ),
        (
            FakeAdapter(
                echo=True,
                scripted_requests=[ValueError("expired credentials")],
                request_failure=terminal("auth"),
            ),
            None,
            "auth_error",
        ),
        (FakeAdapter(echo=True, open_seconds=0.001), 0.0, "timed_out_error"),
    ],
    ids=["retries_exhausted", "auth", "timed_out"],
)
def test_generate_many_records_retries_a_saved_failure(
    tmp_path: Path,
    adapter: FakeAdapter,
    max_working_seconds_per_input: float | None,
    kind: GenerationErrorKind,
) -> None:

    async def scenario() -> None:
        llm = llm_from_adapter(adapter, shared_backoff=fast_shared_backoff(), max_requests=1)
        resume_path = tmp_path / "records.jsonl"
        first = await llm.generate_many_records(
            ["a"],
            resume_path=resume_path,
            max_working_seconds_per_input=max_working_seconds_per_input,
        )
        assert first[0].kind == kind
        second = await llm.generate_many_records(["a"], resume_path=resume_path)
        assert _outputs(second) == ["a"]
        third = await llm.generate_many_records(["a"], resume_path=resume_path)
        assert _outputs(third) == ["a"]
        assert adapter.bound_adapters[0].open_count == 2

    run_with_timeout(scenario())


@pytest.mark.parametrize(
    ("adapter", "kind"),
    [
        (FakeAdapter(scripted_requests=[billed(REFUSAL)]), "refusal_error"),
        (
            FakeAdapter(
                scripted_requests=[ValueError("rejected")], request_failure=terminal("rejected")
            ),
            "rejected_error",
        ),
    ],
    ids=["refusal", "rejected"],
)
def test_generate_many_records_reuses_a_terminal_error_record(
    tmp_path: Path, adapter: FakeAdapter, kind: GenerationErrorKind
) -> None:

    async def scenario() -> None:
        llm = llm_from_adapter(adapter, shared_backoff=fast_shared_backoff())
        resume_path = tmp_path / "records.jsonl"
        generated = await llm.generate_many_records(["a"], resume_path=resume_path)
        restored = await llm.generate_many_records(["a"], resume_path=resume_path)
        assert generated[0].kind == kind
        assert restored[0].kind == kind
        assert adapter.bound_adapters[0].open_count == 1

    run_with_timeout(scenario())


def test_generate_many_records_without_input_ids_replaces_changed_input_lists(
    tmp_path: Path,
) -> None:

    async def scenario() -> None:
        adapter = FakeAdapter(echo=True)
        llm = llm_from_adapter(adapter, shared_backoff=fast_shared_backoff())
        resume_path = tmp_path / "records.jsonl"
        first = await llm.generate_many_records(["a", "b"], resume_path=resume_path)
        reordered = await llm.generate_many_records(["b", "a"], resume_path=resume_path)
        added = await llm.generate_many_records(["b", "a", "c"], resume_path=resume_path)
        deleted = await llm.generate_many_records(["b"], resume_path=resume_path)
        assert _outputs(first) == ["a", "b"]
        assert _outputs(reordered) == ["b", "a"]
        assert _outputs(added) == ["b", "a", "c"]
        assert _outputs(deleted) == ["b"]
        assert adapter.bound_adapters[0].open_count == 8

    run_with_timeout(scenario())


def test_generate_many_records_replaces_a_changed_binding_or_identity_mode(tmp_path: Path) -> None:

    async def scenario() -> None:
        adapter = FakeAdapter(echo=True)
        position_llm = llm_from_adapter(adapter, shared_backoff=fast_shared_backoff())
        resume_path = tmp_path / "records.jsonl"
        await position_llm.generate_many_records(["a"], resume_path=resume_path)
        changed_llm = position_llm.bind(system_prompt="changed")
        await changed_llm.generate_many_records(["a"], resume_path=resume_path)
        await changed_llm.generate_many_records(
            ["a"], resume_path=resume_path, input_ids=["input-a"]
        )
        await changed_llm.generate_many_records(["a"], resume_path=resume_path)
        assert adapter.bound_adapters[0].open_count == 1
        assert adapter.bound_adapters[1].open_count == 3
        assert _resume_header(resume_path).input_ids is None

    run_with_timeout(scenario())


def test_generate_many_records_input_ids_support_batch_edits_and_equal_inputs(
    tmp_path: Path,
) -> None:

    async def scenario() -> None:
        adapter = FakeAdapter(echo=True)
        llm = llm_from_adapter(adapter, shared_backoff=fast_shared_backoff())
        resume_path = tmp_path / "records.jsonl"
        first = await llm.generate_many_records(
            ["same", "same"],
            resume_path=resume_path,
            input_ids=["left", "right"],
        )
        reordered = await llm.generate_many_records(
            ["same", "same"],
            resume_path=resume_path,
            input_ids=["right", "left"],
        )
        added = await llm.generate_many_records(
            ["same", "third", "same"],
            resume_path=resume_path,
            input_ids=["right", "third", "left"],
        )
        deleted = await llm.generate_many_records(
            ["third", "same"],
            resume_path=resume_path,
            input_ids=["third", "left"],
        )
        restored = await llm.generate_many_records(
            ["third", "same", "same"],
            resume_path=resume_path,
            input_ids=["third", "left", "right"],
        )
        changed = await llm.generate_many_records(
            ["third", "changed", "same"],
            resume_path=resume_path,
            input_ids=["third", "left", "right"],
        )
        assert _outputs(first) == ["same", "same"]
        assert _outputs(reordered) == ["same", "same"]
        assert _outputs(added) == ["same", "third", "same"]
        assert _outputs(deleted) == ["third", "same"]
        assert _outputs(restored) == ["third", "same", "same"]
        assert _outputs(changed) == ["third", "changed", "same"]
        assert adapter.bound_adapters[0].open_count == 5
        assert _resume_header(resume_path).input_ids == ("third", "left", "right")

    run_with_timeout(scenario())


def test_generate_many_records_rejects_invalid_input_ids_before_requests(tmp_path: Path) -> None:

    async def scenario() -> None:
        adapter = FakeAdapter(echo=True)
        llm = llm_from_adapter(adapter)
        resume_path = tmp_path / "records.jsonl"
        with pytest.raises(ValueError, match="input_ids"):
            await llm.generate_many_records(
                ["a", "b"], resume_path=resume_path, input_ids=["same", "same"]
            )
        with pytest.raises(ValueError, match="input_ids"):
            await llm.generate_many_records(
                ["a", "b"], resume_path=resume_path, input_ids=["only-one"]
            )
        assert not resume_path.exists()
        assert adapter.bound_adapters[0].open_count == 0

    run_with_timeout(scenario())


@pytest.mark.parametrize(
    "resume_text",
    [
        "",
        "not json\n",
        '{"format_version": 999, "config_fingerprint": "x", "input_ids": null, "input_fingerprints": []}\n',
        '{\n  "format_version": 6,\n  "config_fingerprint": "x",\n  "identity_mode": "position",\n  "items": []\n}\n',
        '{"format_version": 7, "config_fingerprint": "x", "input_ids": null, "input_fingerprints": []}\n',
        '{"unrelated": true}\n',
        '{"format_version": "8", "config_fingerprint": "x", "input_ids": null, "input_fingerprints": []}\n',
        '{"format_version": true, "config_fingerprint": "x", "input_ids": null, "input_fingerprints": []}\n',
        '{"format_version": 8, "config_fingerprint": "x", "input_ids": null, "input_fingerprints": [], "unknown": true}\n',
        '{"format_version": 8, "config_fingerprint": "x", "input_ids": ["a", "a"], "input_fingerprints": ["f", "g"]}\n',
    ],
    ids=[
        "empty",
        "malformed",
        "unsupported-version",
        "pretty-printed-version-6",
        "version-7",
        "unrelated-json",
        "string-version",
        "boolean-version",
        "unknown-field",
        "duplicate-input-ids",
    ],
)
def test_generate_many_records_preserves_an_unrecognized_file(
    tmp_path: Path, resume_text: str
) -> None:

    async def scenario() -> None:
        resume_path = tmp_path / "records.jsonl"
        _ = resume_path.write_text(resume_text)
        adapter = FakeAdapter(echo=True)
        llm = llm_from_adapter(adapter)
        with pytest.raises(ValueError, match="resume"):
            await llm.generate_many_records(["a"], resume_path=resume_path)
        assert resume_path.read_text() == resume_text
        assert adapter.bound_adapters[0].open_count == 0

    run_with_timeout(scenario())


def test_generate_many_records_persists_a_settled_item_before_batch_cancellation(
    tmp_path: Path,
) -> None:

    async def scenario() -> None:
        resume_path = tmp_path / "records.jsonl"
        first_adapter = FakeAdapter(echo=True, hang_from_open=2)
        first_llm = llm_from_adapter(
            first_adapter,
            shared_backoff=fast_shared_backoff(max_concurrent_requests=1),
        )
        task = asyncio.create_task(
            first_llm.generate_many_records(["a", "b"], resume_path=resume_path)
        )
        await yield_until(lambda: first_adapter.bound_adapters[0].open_count >= 2)
        _ = task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        resumed_adapter = FakeAdapter(echo=True)
        resumed_llm = llm_from_adapter(resumed_adapter)
        resumed = await resumed_llm.generate_many_records(["a", "b"], resume_path=resume_path)
        assert _outputs(resumed) == ["a", "b"]
        assert resumed_adapter.bound_adapters[0].open_count == 1

    run_with_timeout(scenario())


def _move_record_outside_header(resume_text: str) -> str:
    return resume_text.replace('"input_index":0', '"input_index":1')


def _append_malformed_record_line(resume_text: str) -> str:
    return resume_text + "not json\n"


@pytest.mark.parametrize(
    ("corrupt", "message"),
    [
        (_move_record_outside_header, "outside its header"),
        (_append_malformed_record_line, "invalid resume record line"),
    ],
    ids=["outside-header", "malformed"],
)
def test_generate_many_records_rejects_a_bad_record_line_in_a_reused_file(
    tmp_path: Path, corrupt: Callable[[str], str], message: str
) -> None:

    async def scenario() -> None:
        resume_path = tmp_path / "records.jsonl"
        adapter = FakeAdapter(echo=True)
        llm = llm_from_adapter(adapter)
        await llm.generate_many_records(["a"], resume_path=resume_path)
        resume_text = corrupt(resume_path.read_text())
        _ = resume_path.write_text(resume_text)
        with pytest.raises(ValueError, match=message):
            await llm.generate_many_records(["a"], resume_path=resume_path)
        assert resume_path.read_text() == resume_text
        assert adapter.bound_adapters[0].open_count == 1

    run_with_timeout(scenario())


def test_generate_many_records_ignores_a_cut_off_last_line(tmp_path: Path) -> None:

    async def scenario() -> None:
        resume_path = tmp_path / "records.jsonl"
        first_llm = llm_from_adapter(FakeAdapter(echo=True))
        await first_llm.generate_many_records(["a", "b"], resume_path=resume_path)
        complete_file_bytes = resume_path.read_bytes()
        _ = resume_path.write_bytes(complete_file_bytes[:-10])

        resumed_adapter = FakeAdapter(echo=True)
        resumed_llm = llm_from_adapter(resumed_adapter)
        resumed = await resumed_llm.generate_many_records(["a", "b"], resume_path=resume_path)
        assert _outputs(resumed) == ["a", "b"]
        assert resumed_adapter.bound_adapters[0].open_count == 1
        assert resume_path.read_bytes().count(b"\n") == 3

    run_with_timeout(scenario())


def test_generate_many_records_rejects_concurrent_use_of_one_path(tmp_path: Path) -> None:

    async def scenario() -> None:
        adapter = FakeAdapter(echo=True, hang_from_open=1)
        llm = llm_from_adapter(adapter)
        resume_path = tmp_path / "records.jsonl"
        first_call = asyncio.create_task(llm.generate_many_records(["a"], resume_path=resume_path))
        await yield_until(lambda: adapter.bound_adapters[0].open_count >= 1)
        with pytest.raises(RuntimeError, match="active generate_many_records"):
            await llm.generate_many_records(["b"], resume_path=resume_path)
        assert adapter.bound_adapters[0].open_count == 1
        _ = first_call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first_call

    run_with_timeout(scenario())


def test_generate_many_passes_warm_cache_to_the_batch() -> None:

    async def scenario() -> None:
        opens_pair_up = asyncio.Barrier(2)
        adapter = FakeAdapter(echo=True, open_barrier=opens_pair_up)
        llm = llm_from_adapter(
            adapter, shared_backoff=fast_shared_backoff(max_concurrent_requests=8)
        )
        task = asyncio.create_task(
            llm.generate_many(
                [[UserMessage(content=str(index))] for index in range(3)], warm_cache=True
            )
        )
        await assert_the_first_open_runs_alone(adapter, opens_pair_up)
        assert _outputs(await task) == ["0", "1", "2"]

    run_with_timeout(scenario())


def test_generate_many_records_warm_cache_first_failure_still_admits_the_rest() -> None:

    async def scenario() -> None:
        adapter = FakeAdapter(echo=True, scripted_requests=[TransientError("x")])
        llm = llm_from_adapter(
            adapter,
            shared_backoff=fast_shared_backoff(),
            max_requests=1,
        )
        results = await llm.generate_many_records(
            [[UserMessage(content="a")], [UserMessage(content="b")], [UserMessage(content="c")]],
            warm_cache=True,
        )
        first, second, third = results
        assert first.kind == "retries_exhausted_error"
        assert second.kind == "plain"
        assert second.output == "b"
        assert third.kind == "plain"
        assert third.output == "c"

    run_with_timeout(scenario())


class _RequestFailureRaisesAdapter(FakeAdapter):
    @override
    def request_failure(self, error: Exception) -> RequestFailure:
        raise RuntimeError("request_failure defect")


def test_a_defect_raises_from_generate_many() -> None:

    async def scenario() -> None:
        adapter = _RequestFailureRaisesAdapter(scripted_requests=[ValueError("defect")], echo=True)
        llm = llm_from_adapter(adapter, shared_backoff=fast_shared_backoff())
        with pytest.raises(GenerationError) as raised:
            await llm.generate_many(["a", "b"])
        failure = raised.value
        assert failure.record.kind == "unknown_exception_error"
        assert isinstance(failure.__cause__, RuntimeError)
        assert failure.error_text == "request_failure defect"
        assert failure.request_params is None
        assert [request_record.kind for request_record in failure.request_history.records] == [
            "cut_off"
        ]

    run_with_timeout(scenario())


def test_generate_one_raises_a_defect_as_a_generation_error() -> None:

    async def scenario() -> None:
        adapter = _RequestFailureRaisesAdapter(scripted_requests=[ValueError("defect")])
        llm = llm_from_adapter(adapter, shared_backoff=fast_shared_backoff())
        with pytest.raises(GenerationError) as raised:
            await llm.generate_one([UserMessage(content="a")])
        assert str(raised.value) == "request_failure defect"

    run_with_timeout(scenario())


@pytest.mark.parametrize(
    "adapter",
    [
        _RequestFailureRaisesAdapter(scripted_requests=[ValueError("defect")]),
        _RequestFailureRaisesAdapter(stream=_FailsAfterFirstItemStream()),
    ],
    ids=["open", "mid_stream"],
)
def test_stream_one_raises_a_defect_as_a_generation_error(adapter: FakeAdapter) -> None:

    async def scenario() -> None:
        llm = llm_from_adapter(adapter, shared_backoff=fast_shared_backoff())
        handle = llm.stream_one([UserMessage(content="hi")])
        with pytest.raises(GenerationError) as raised:
            async with handle:
                await handle.final()
        assert raised.value.record.kind == "unknown_exception_error"
        assert str(raised.value) == "request_failure defect"
        assert handle.abandoned is None

    run_with_timeout(scenario())


def test_an_escaped_defect_keeps_the_billing_of_the_request_it_cut_off() -> None:

    async def scenario() -> None:
        stream = _FailsAfterFirstItemStream()
        stream._usage_reported = USAGE
        llm = llm_from_adapter(
            _RequestFailureRaisesAdapter(stream=stream), shared_backoff=fast_shared_backoff()
        )
        with pytest.raises(GenerationError) as raised:
            async with llm.stream_one([UserMessage(content="hi")]) as handle:
                await handle.final()
        assert raised.value.record.kind == "unknown_exception_error"
        (cut_off,) = raised.value.request_history.records
        assert cut_off.kind == "cut_off"
        assert raised.value.record.usage == USAGE

    run_with_timeout(scenario())


class _RequestIdRaisesAdapter(FakeAdapter):
    @override
    def request_id_from_error(self, error: Exception) -> str | None:
        raise StopAsyncIteration("request ID defect")


class _BillingRaisesStream(_FailsAfterFirstItemStream):
    @override
    def provider_billing(self) -> None:
        raise RuntimeError("billing defect")


@pytest.mark.parametrize(
    ("adapter_type", "stream_type", "quota_paused"),
    [
        (_RequestFailureRaisesAdapter, _FailsAfterFirstItemStream, False),
        (_RequestIdRaisesAdapter, _FailsAfterFirstItemStream, True),
        (FakeAdapter, _BillingRaisesStream, True),
    ],
    ids=["request_failure", "request_id", "provider_billing"],
)
def test_a_failure_handling_defect_closes_the_stream_and_returns_the_permit(
    adapter_type: type[FakeAdapter], stream_type: type[FakeStream], *, quota_paused: bool
) -> None:

    async def scenario() -> None:
        shared_backoff = fast_shared_backoff(max_concurrent_requests=1)
        stream = stream_type()
        adapter = adapter_type(stream=stream, request_failure=transient(pauses_quota=True))
        llm = llm_from_adapter(adapter, shared_backoff=shared_backoff)
        async with llm.stream_one([UserMessage(content="hi")]) as handle:
            with pytest.raises(GenerationError) as raised:
                async for _item in handle:
                    pass
            assert raised.value.record.kind == "unknown_exception_error"
            assert stream.closed
            assert (shared_backoff._pause_until != _NEVER) == quota_paused
            async with shared_backoff.admitted(budget_seconds=1.0):
                pass

    run_with_timeout(scenario())


def test_iterating_after_a_failed_final_raises_the_finished_error() -> None:

    async def scenario() -> None:
        llm = llm_from_adapter(
            FakeAdapter(stream=_FinalRaisesStream()), shared_backoff=fast_shared_backoff()
        )
        async with llm.stream_one([UserMessage(content="hi")]) as handle:
            with pytest.raises(GenerationError):
                await handle.final()
            with pytest.raises(RuntimeError, match="stream is finished"):
                await anext(handle)

    run_with_timeout(scenario())


class _RequestFailureRaisesOverStagedResponseAdapter(_RequestFailureRaisesAdapter):
    _bound_adapter_class = _InterpretRaisesBoundAdapter


def test_a_defect_over_a_staged_response_keeps_the_request_and_its_billing() -> None:

    async def scenario() -> None:
        adapter = _RequestFailureRaisesOverStagedResponseAdapter()
        llm = llm_from_adapter(adapter, shared_backoff=fast_shared_backoff())
        with pytest.raises(GenerationError) as raised:
            await llm.generate_one([UserMessage(content="a")])
        (record,) = _settled_request_records(raised.value.request_history.records)
        assert record.usage == USAGE
        assert raised.value.usage == USAGE

    run_with_timeout(scenario())


def test_stream_cancelled_mid_iteration_releases_the_permit() -> None:

    async def scenario() -> None:
        stream = _HangingStream()
        adapter = FakeAdapter(stream=stream)
        shared_backoff = fast_shared_backoff(max_concurrent_requests=1)
        llm = llm_from_adapter(adapter, shared_backoff=shared_backoff)
        async with llm.stream_one([UserMessage(content="hi")]) as handle:
            consumer = asyncio.create_task(anext(handle))
            await yield_until(lambda: stream.suspended)
            _ = consumer.cancel()
            with pytest.raises(asyncio.CancelledError):
                await consumer
            # Still inside the block, so only the cancellation can have freed the one permit.
            async with shared_backoff.admitted(budget_seconds=1.0):
                pass

    run_with_timeout(scenario())


def test_a_stream_cancelled_during_the_open_returns_the_permit_and_sets_its_abandoned() -> None:
    """A failed __aenter__ must release admission because __aexit__ cannot run."""

    async def scenario() -> None:
        shared_backoff = fast_shared_backoff(max_concurrent_requests=1)
        adapter = FakeAdapter(hang_from_open=1)
        llm = llm_from_adapter(adapter, shared_backoff=shared_backoff)
        handle = llm.stream_one([UserMessage(content="hi")])

        async def enter_and_leave() -> None:
            async with handle:
                pass

        with pytest.raises(TimeoutError):
            await time_out_when(enter_and_leave(), adapter.bound_adapters[0].hang_reached.is_set)
        assert handle.abandoned is not None
        async with shared_backoff.admitted(budget_seconds=1.0):
            pass

    run_with_timeout(scenario())


@pytest.mark.parametrize(
    ("usage_reported", "expected_usage"),
    [(USAGE_STREAM, USAGE_STREAM), (None, ZERO_USAGE)],
    ids=["running_report_present", "no_running_report"],
)
def test_a_stream_cancelled_inside_the_block_sets_its_abandoned(
    usage_reported: Usage | None, expected_usage: Usage
) -> None:

    async def scenario() -> None:
        stream = _HangingStream()
        stream._usage_reported = usage_reported
        adapter = FakeAdapter(stream=stream)
        llm = llm_from_adapter(adapter, shared_backoff=fast_shared_backoff())
        handle = llm.stream_one([UserMessage(content="hi")])

        async def drain() -> None:
            async with handle:
                async for _item in handle:
                    pass

        with pytest.raises(TimeoutError):
            await time_out_when(drain(), lambda: stream.suspended)
        abandoned = handle.abandoned
        assert abandoned is not None
        (cut_off,) = abandoned.request_history.records
        assert cut_off.kind == "cut_off"
        assert (cut_off.billing is None) == (usage_reported is None)
        assert abandoned.usage == expected_usage
        assert abandoned.request_history.model == adapter.model

    run_with_timeout(scenario())


@pytest.mark.parametrize("stream_type", [_FailingCloseStream, _BillingRaisesStream])
def test_stream_cleanup_preserves_the_callers_exception_and_returns_the_permit(
    stream_type: type[FakeStream],
) -> None:

    async def scenario() -> None:
        shared_backoff = fast_shared_backoff(max_concurrent_requests=1)
        stream = stream_type()
        llm = llm_from_adapter(FakeAdapter(stream=stream), shared_backoff=shared_backoff)
        with pytest.raises(KeyError, match="application error"):
            async with llm.stream_one("hi"):
                raise KeyError("application error")
        assert stream.closed
        async with shared_backoff.admitted(budget_seconds=1.0):
            pass

    run_with_timeout(scenario())


@pytest.mark.parametrize(
    "block_exit", ["before_first_item", "after_first_item", "application_exception"]
)
def test_a_block_left_before_the_outcome_sets_abandoned_with_the_first_item_time(
    block_exit: Literal["before_first_item", "after_first_item", "application_exception"],
) -> None:

    async def leave(handle: StreamHandle[str]) -> None:
        async with handle:
            if block_exit == "before_first_item":
                return
            _ = await anext(handle)
            if block_exit == "application_exception":
                raise ValueError("application failure")

    async def scenario() -> None:
        llm = llm_from_adapter(FakeAdapter(), shared_backoff=fast_shared_backoff())
        handle = llm.stream_one("hi")
        if block_exit == "application_exception":
            with pytest.raises(ValueError, match="application failure"):
                await leave(handle)
        else:
            await leave(handle)
        abandoned = handle.abandoned
        assert abandoned is not None
        (cut_off,) = abandoned.request_history.records
        assert cut_off.kind == "cut_off"
        assert (cut_off.first_item_after_seconds is not None) == (
            block_exit != "before_first_item"
        )

    run_with_timeout(scenario())


@pytest.mark.parametrize(
    ("stream", "request_failure"),
    [
        (FakeStream(interpretation=REFUSAL), terminal("unknown_exception")),
        (FakeStream(interpretation=_PROVIDER_FAILED_TRANSIENTLY), terminal("unknown_exception")),
        (_FailsAfterFirstItemStream(), transient(pauses_quota=False)),
        (_UnnamedItemErrorStream(), terminal("unknown_exception")),
        (_ProtocolErrorStream(), terminal("unknown_exception")),
    ],
    ids=[
        "refusal",
        "provider_failed_transiently",
        "mid_stream_failure",
        "unplaceable_item_error",
        "protocol_error",
    ],
)
def test_a_stream_cancelled_after_final_raised_sets_no_abandoned(
    stream: FakeStream, request_failure: RequestFailure
) -> None:

    async def scenario() -> None:
        llm = llm_from_adapter(
            FakeAdapter(stream=stream, request_failure=request_failure),
            shared_backoff=fast_shared_backoff(),
        )
        handle = llm.stream_one([UserMessage(content="hi")])
        hang_reached = asyncio.Event()

        async def consume() -> None:
            async with handle:
                with pytest.raises(GenerationError):
                    await handle.final()
                hang_reached.set()
                await asyncio.Event().wait()

        with pytest.raises(TimeoutError):
            await time_out_when(consume(), hang_reached.is_set)
        assert handle.abandoned is None

    run_with_timeout(scenario())


_MID_STREAM_RETRY_AFTER_SECONDS = 30.0
"""The failing stream's wait, below the default `max_wait_seconds`."""


def test_a_mid_stream_rate_limit_pauses_the_rate_limit_quota() -> None:

    async def scenario() -> None:
        shared_backoff = SharedBackoff()
        stream = _RaisesItsOwnTransientErrorStream()
        llm = llm_from_adapter(FakeAdapter(stream=stream), shared_backoff=shared_backoff)
        before_monotonic_seconds = time.monotonic()
        async with llm.stream_one([UserMessage(content="hi")]) as handle:
            with pytest.raises(GenerationError) as raised:
                async for _item in handle:
                    pass
        assert raised.value.__cause__ is stream.error
        # A server-stated wait is followed un-jittered, so the pause is that wait from the failure.
        assert (
            shared_backoff._pause_until
            >= before_monotonic_seconds + _MID_STREAM_RETRY_AFTER_SECONDS
        )

    run_with_timeout(scenario())


def test_a_failure_after_the_drained_stream_returned_its_permit_still_pauses_the_quota() -> None:

    async def scenario() -> None:
        shared_backoff = fast_shared_backoff()
        adapter = FakeAdapter(
            stream=_FinalRaisesStream(), request_failure=transient(pauses_quota=True)
        )
        llm = llm_from_adapter(adapter, shared_backoff=shared_backoff)
        async with llm.stream_one([UserMessage(content="hi")]) as handle:
            async for _item in handle:
                pass
            assert shared_backoff._permits_held == 0
            with pytest.raises(GenerationError) as raised:
                await handle.final()
        (record,) = _settled_request_records(raised.value.request_history.records)
        assert isinstance(record.error, TransientErrorRecord)
        assert record.error.pauses_quota
        assert shared_backoff._pause_until != _NEVER

    run_with_timeout(scenario())


def test_a_streamed_response_reporting_a_quota_pause_pauses_the_quota() -> None:

    async def scenario() -> None:
        shared_backoff = fast_shared_backoff()
        outcome = ProviderFailedTransiently(
            error_text=_PROVIDER_FAILURE_REASON,
            pauses_quota=True,
            assistant_message=REJECTED_ASSISTANT_MESSAGE,
        )
        llm = llm_from_adapter(
            FakeAdapter(stream=FakeStream(interpretation=outcome)), shared_backoff=shared_backoff
        )
        async with llm.stream_one([UserMessage(content="hi")]) as handle:
            with pytest.raises(GenerationError) as raised:
                await handle.final()
        assert raised.value.record.kind == "retry_unavailable_error"
        assert shared_backoff._pause_until != _NEVER

    run_with_timeout(scenario())


class _RaisesItsOwnTransientErrorStream(FakeStream):
    def __init__(self) -> None:
        super().__init__()
        self.error = TransientError(
            "rate limited mid-stream",
            pauses_quota=True,
            retry_after_seconds=_MID_STREAM_RETRY_AFTER_SECONDS,
        )

    @override
    async def items(self) -> AsyncIterator[StreamItem]:
        yield "a"
        raise self.error


class _CloseRaisesBaseExceptionStream(FakeStream):
    @override
    async def close(self) -> None:
        self.closed = True
        raise KeyboardInterrupt("interrupted during teardown")


def test_a_close_raising_a_base_exception_still_sets_the_abandoned() -> None:

    async def scenario() -> None:
        llm = llm_from_adapter(
            FakeAdapter(
                stream=_CloseRaisesBaseExceptionStream(),
                request_failure=transient(pauses_quota=False),
            ),
            shared_backoff=fast_shared_backoff(),
        )
        handle = llm.stream_one([UserMessage(content="hi")])
        hang_reached = asyncio.Event()

        async def consume() -> None:
            async with handle:
                hang_reached.set()
                await asyncio.Event().wait()

        with pytest.raises(KeyboardInterrupt):
            await time_out_when(consume(), hang_reached.is_set)
        abandoned = handle.abandoned
        assert abandoned is not None
        assert abandoned.request_history.model == "fake-model"

    run_with_timeout(scenario())


_MID_STREAM_TRANSIENT_ERROR_TEXT = "open stream failed during iteration: dropped mid-stream"


@pytest.mark.parametrize(
    ("request_failure", "usage_reported", "record_error_text"),
    [
        (transient(pauses_quota=False), USAGE_STREAM, _MID_STREAM_TRANSIENT_ERROR_TEXT),
        (transient(pauses_quota=False), None, _MID_STREAM_TRANSIENT_ERROR_TEXT),
        (terminal("auth"), USAGE_STREAM, None),
        (terminal("unknown_exception"), USAGE_STREAM, None),
        (terminal("unknown_exception"), None, None),
    ],
    ids=[
        "transient_reported",
        "transient_unreported",
        "auth_reported",
        "unknown_exception_reported",
        "unknown_exception_unreported",
    ],
)
def test_a_stream_that_broke_after_items_records_what_the_provider_reported(
    request_failure: RequestFailure,
    usage_reported: Usage | None,
    record_error_text: str | None,
) -> None:

    async def scenario() -> None:
        stream = _FailsAfterFirstItemStream()
        stream._usage_reported = usage_reported
        llm = llm_from_adapter(
            FakeAdapter(stream=stream, request_failure=request_failure),
            shared_backoff=fast_shared_backoff(),
        )
        async with llm.stream_one([UserMessage(content="hi")]) as handle:
            with pytest.raises(GenerationError) as raised:
                async for _item in handle:
                    pass
        (record,) = _settled_request_records(raised.value.request_history.records)
        assert (None if record.error is None else str(record.error)) == record_error_text
        assert (record.billing is None) == (usage_reported is None)
        expected_usage = ZERO_USAGE if usage_reported is None else usage_reported
        assert record.usage == expected_usage
        assert raised.value.usage == expected_usage

    run_with_timeout(scenario())


def test_stream_sends_one_request_when_final_follows_the_block() -> None:

    async def scenario() -> None:
        adapter = FakeAdapter()
        llm = llm_from_adapter(adapter, shared_backoff=fast_shared_backoff())
        handle = llm.stream_one([UserMessage(content="hi")])
        async with handle:
            async for _item in handle:
                pass
        with pytest.raises(RuntimeError, match="finished"):
            await handle.final()
        assert adapter.bound_adapters[0].open_count == 1

    run_with_timeout(scenario())


def test_stream_unentered_handle_raises_instead_of_opening() -> None:

    async def scenario() -> None:
        adapter = FakeAdapter()
        llm = llm_from_adapter(adapter, shared_backoff=fast_shared_backoff())
        handle = llm.stream_one([UserMessage(content="hi")])
        with pytest.raises(RuntimeError, match="async with"):
            await anext(handle)
        with pytest.raises(RuntimeError, match="async with"):
            await handle.final()
        assert adapter.bound_adapters[0].open_count == 0

    run_with_timeout(scenario())


class _RecordingOperation:
    def __init__(self, calls: list[str]) -> None:
        self._calls = calls

    def current(self) -> AbstractContextManager[None]:
        return nullcontext()

    def conclude(self, outcome: object) -> None:
        self._calls.append(f"conclude {type(outcome).__name__}")

    def end(self) -> None:
        self._calls.append("end")


class _RecordingObserver:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def generation_started(
        self, start: GenerationStart
    ) -> ObservedOperation[GenerationOutcome[object] | AbandonedStreamRecord]:
        self.calls.append(f"generation_started {start.model}")
        return _RecordingOperation(self.calls)

    def dispatch_started(
        self, tool_call: ToolCall
    ) -> ObservedOperation[DispatchOutcome | Exception]:
        self.calls.append(f"dispatch_started {tool_call.name}")
        return _RecordingOperation(self.calls)

    def embedding_request_started(
        self, start: EmbeddingRequestStart
    ) -> ObservedOperation[EmbeddingRequestRecord]:
        self.calls.append(f"embedding_request_started {start.model}")
        return _RecordingOperation(self.calls)


def test_a_stream_reports_one_outcome_and_one_end_despite_later_misuse() -> None:

    async def scenario() -> None:
        observer = _RecordingObserver()
        llm = llm_from_adapter(
            FakeAdapter(), shared_backoff=fast_shared_backoff(), observer=observer
        )
        handle = llm.stream_one("hi")
        async with handle:
            _ = [item async for item in handle]
            await handle.final()
        with pytest.raises(RuntimeError, match="finished"):
            await anext(handle)
        with pytest.raises(RuntimeError, match="already entered"):
            async with handle:
                pass
        assert observer.calls == [
            "generation_started fake-model",
            "conclude PlainGeneration",
            "end",
        ]

    run_with_timeout(scenario())


@pytest.mark.parametrize(
    ("path", "expected_calls"),
    [
        ("generate", ["generation_started fake-model", "end"]),
        (
            "stream",
            ["generation_started fake-model", "conclude AbandonedStreamRecord", "end"],
        ),
    ],
)
def test_an_input_cancelled_during_its_open_ends_its_operation(
    path: GenerationPath, expected_calls: list[str]
) -> None:

    async def scenario() -> None:
        observer = _RecordingObserver()
        adapter = FakeAdapter(hang_from_open=1)
        llm = llm_from_adapter(adapter, shared_backoff=fast_shared_backoff(), observer=observer)
        with pytest.raises(TimeoutError):
            await time_out_when(
                _generate_through(path, llm), adapter.bound_adapters[0].hang_reached.is_set
            )
        assert observer.calls == expected_calls

    run_with_timeout(scenario())


@pytest.mark.parametrize("raise_at_start", [True, False], ids=["start", "operation"])
def test_an_observer_that_raises_never_changes_what_a_call_returns_or_raises(
    *, raise_at_start: bool, caplog: pytest.LogCaptureFixture
) -> None:

    async def scenario() -> None:
        observer = RaisingObserver(raise_at_start=raise_at_start)
        llm = llm_from_adapter(
            FakeAdapter(echo=True), shared_backoff=fast_shared_backoff(), observer=observer
        )
        failing_llm = llm_from_adapter(
            FakeAdapter(rejected_messages=[RejectedMessages(error_text="misconfigured")]),
            shared_backoff=fast_shared_backoff(),
            observer=observer,
        )
        assert (await llm.generate_one("hi")).output == "hi"
        results = await llm.generate_many(["a", "b"])
        assert [result.output for result in results if result.kind == "plain"] == [
            "a",
            "b",
        ]
        async with llm.stream_one("hi") as stream:
            assert (await stream.final()).output == "hi"
        with pytest.raises(GenerationError):
            await failing_llm.generate_one("hi")
        outcome = await ToolManager([], observer=observer).dispatch(
            ToolCall(id="call1", name="missing", args_json="{}")
        )
        assert outcome.kind == "unknown_tool"
        assert "the observer raised" in caplog.text

    with caplog.at_level(logging.WARNING, logger="langchaint.common.observed_operation"):
        run_with_timeout(scenario())


def test_stream_passes_items_through_and_assembles_final() -> None:

    async def scenario() -> None:
        llm = llm_from_adapter(FakeAdapter())
        async with llm.stream_one([UserMessage(content="hi")]) as handle:
            collected_items = [item async for item in handle]
            generation = await handle.final()
        assert collected_items == ["ok", FAKE_TOOL_CALL]
        assert generation.output == "ok"
        assert generation.stop_reason == "stop"
        assert generation.request_history.model == "fake-model"
        assert generation.request_history.provider_name == "fake"
        (record,) = generation.request_records
        assert record.error is None
        assert record.elapsed_seconds >= 0.0

    run_with_timeout(scenario())


def test_stream_final_provider_failed_transiently_fails_the_item_with_retry_unavailable() -> None:

    async def scenario() -> None:
        adapter = FakeAdapter(stream=FakeStream(interpretation=_PROVIDER_FAILED_TRANSIENTLY))
        llm = llm_from_adapter(adapter, shared_backoff=fast_shared_backoff())
        async with llm.stream_one([UserMessage(content="hi")]) as handle:
            with pytest.raises(GenerationError) as retry_unavailable:
                await handle.final()
        failure = retry_unavailable.value
        assert failure.error_text == _PROVIDER_FAILURE_REASON
        assert failure.usage.cost_in_usd == 0.25
        (record,) = _settled_request_records(failure.request_history.records)
        assert str(record.error) == _PROVIDER_FAILURE_REASON
        assert record.assistant_message == REJECTED_ASSISTANT_MESSAGE
        assert failure.request_provider_data[0].raw is not None
        assert isinstance(failure.__cause__, TransientError)
        assert str(failure.__cause__) == str(record.error)
        assert adapter.bound_adapters[0].open_count == 1

    run_with_timeout(scenario())


def test_a_stream_that_drops_mid_stream_records_the_id_its_open_response_carried() -> None:

    async def scenario() -> None:
        adapter = FakeAdapter(stream=_FailsBeforeFirstItemStream())
        llm = llm_from_adapter(adapter, shared_backoff=fast_shared_backoff())
        async with llm.stream_one([UserMessage(content="hi")]) as handle:
            with pytest.raises(GenerationError) as raised:
                await handle.final()
        (record,) = _settled_request_records(raised.value.request_history.records)
        assert record.response_id is None
        assert record.request_id == "req-fake-stream"

    run_with_timeout(scenario())


def test_the_request_id_an_error_names_outranks_the_streams_own() -> None:

    async def scenario() -> None:
        adapter = FakeAdapter(
            stream=_FailsWithARequestIdBeforeFirstItemStream(),
            request_failure=transient(pauses_quota=False),
        )
        llm = llm_from_adapter(adapter, shared_backoff=fast_shared_backoff())
        async with llm.stream_one([UserMessage(content="hi")]) as handle:
            with pytest.raises(GenerationError) as raised:
                await anext(handle)
        (record,) = _settled_request_records(raised.value.request_history.records)
        assert record.request_id == "req-from-items-error"

    run_with_timeout(scenario())


def test_stream_retry_populates_request_records() -> None:

    async def scenario() -> None:
        adapter = FakeAdapter(
            scripted_requests=[RequestIdError("connection reset", "req-from-open-failure")],
            request_failure=transient(pauses_quota=False),
        )
        llm = llm_from_adapter(adapter, shared_backoff=fast_shared_backoff())
        async with llm.stream_one([UserMessage(content="hi")]) as handle:
            generation = await handle.final()
        assert generation.output == "ok"
        failed, succeeded = generation.request_records
        assert str(failed.error) == "connection reset"
        assert (failed.model_served, failed.response_id) == (None, None)
        assert failed.request_id == "req-from-open-failure"
        assert succeeded.error is None
        assert succeeded.model_served == "fake-model-served"
        assert succeeded.response_id == "fake-response-2"
        assert succeeded.request_id == "req-fake-response-2"
        assert failed.started_after_seconds + failed.elapsed_seconds <= (
            succeeded.started_after_seconds
        )

    run_with_timeout(scenario())


def test_a_drained_stream_records_first_item_after_seconds() -> None:

    async def scenario() -> None:
        llm = llm_from_adapter(FakeAdapter(), shared_backoff=fast_shared_backoff())
        async with llm.stream_one([UserMessage(content="hi")]) as handle:
            _ = [item async for item in handle]
            generation = await handle.final()
        (record,) = generation.request_records
        assert record.first_item_after_seconds is not None

    run_with_timeout(scenario())


def test_a_non_stream_request_leaves_its_first_item_stamp_unset() -> None:

    async def scenario() -> None:
        llm = llm_from_adapter(FakeAdapter(), shared_backoff=fast_shared_backoff())
        generation = await llm.generate_one([UserMessage(content="hi")])
        (record,) = generation.request_records
        assert record.first_item_after_seconds is None

    run_with_timeout(scenario())


def test_stream_open_rejected_carries_the_prior_requests_records() -> None:

    async def scenario() -> None:
        adapter = FakeAdapter(
            scripted_requests=[TransientError("connection reset"), ValueError("boom")],
            request_failure=terminal("rejected"),
        )
        llm = llm_from_adapter(adapter, shared_backoff=fast_shared_backoff())
        with pytest.raises(GenerationError) as rejected:
            async with llm.stream_one([UserMessage(content="hi")]):
                pass
        assert isinstance(rejected.value.__cause__, ValueError)
        assert rejected.value.record.kind == "rejected_error"
        assert rejected.value.record.error_text == "boom"
        transient_record, rejected_record = _settled_request_records(
            rejected.value.request_history.records
        )
        assert str(transient_record.error) == "connection reset"
        assert rejected_record.error is None
        assert rejected_record.usage == ZERO_USAGE

    run_with_timeout(scenario())


@pytest.mark.parametrize("path", GENERATION_PATHS)
def test_a_terminal_failure_that_pauses_the_quota_pauses_it_and_stops_the_retry(
    path: GenerationPath,
) -> None:

    async def scenario() -> None:
        adapter = FakeAdapter(
            scripted_requests=[RuntimeError("throttled")],
            request_failure=RequestFailure(
                kind="provider_failed_terminally", pauses_quota=True, retry_after_seconds=None
            ),
        )
        shared_backoff = fast_shared_backoff()
        llm = llm_from_adapter(adapter, shared_backoff=shared_backoff)
        with pytest.raises(GenerationError) as raised:
            await _generate_through(path, llm)
        assert adapter.bound_adapters[0].open_count == 1
        assert raised.value.record.kind == "provider_failed_terminally_error"
        # Only a pausing RequestFailure moves _pause_until off the sentinel.
        assert shared_backoff._pause_until != _NEVER

    run_with_timeout(scenario())


@pytest.mark.parametrize("path", GENERATION_PATHS)
def test_a_retry_after_sets_the_minimum_private_wait(path: GenerationPath) -> None:
    """Set retry_after_seconds above the 0.001-second private ceiling to distinguish the two waits."""

    async def scenario() -> None:
        retry_after_seconds = 0.02
        adapter = FakeAdapter(
            scripted_requests=[RuntimeError("slow down")],
            request_failure=RequestFailure(
                kind="transient", pauses_quota=False, retry_after_seconds=retry_after_seconds
            ),
        )
        shared_backoff = fast_shared_backoff(max_wait_seconds=1.0)
        llm = llm_from_adapter(adapter, shared_backoff=shared_backoff, max_requests=2)
        started_at = time.monotonic()
        _ = await _generate_through(path, llm)
        assert time.monotonic() - started_at >= retry_after_seconds
        assert adapter.bound_adapters[0].open_count == 2

    run_with_timeout(scenario())


def test_stream_item_failure_after_open_is_not_retried() -> None:

    async def scenario() -> None:
        adapter = FakeAdapter(stream=_FailsBeforeFirstItemStream())
        llm = llm_from_adapter(adapter, shared_backoff=fast_shared_backoff())
        async with llm.stream_one([UserMessage(content="hi")]) as handle:
            with pytest.raises(GenerationError) as raised:
                await anext(handle)
        assert adapter.bound_adapters[0].open_count == 1
        (record,) = _settled_request_records(raised.value.request_history.records)
        assert str(record.error) == "dropped before the first item"
        assert record.first_item_after_seconds is None

    run_with_timeout(scenario())


def test_stream_record_and_elapsed_end_at_exhaustion_not_at_final() -> None:
    idle_seconds = 0.02

    async def scenario() -> None:
        llm = llm_from_adapter(FakeAdapter())
        async with llm.stream_one([UserMessage(content="hi")]) as handle:
            async for _item in handle:
                pass
            await asyncio.sleep(idle_seconds)
            generation = await handle.final()
        assert generation.request_history.elapsed_seconds < idle_seconds

    run_with_timeout(scenario())


def test_stream_final_is_idempotent() -> None:

    async def scenario() -> None:
        llm = llm_from_adapter(FakeAdapter())
        async with llm.stream_one([UserMessage(content="hi")]) as handle:
            first: PlainGeneration[str] = await handle.final()
            second: PlainGeneration[str] = await handle.final()
        assert first is second

    run_with_timeout(scenario())


@pytest.mark.parametrize(
    "stream",
    [
        FakeStream(interpretation=REFUSAL),
        FakeStream(interpretation=_PROVIDER_FAILED_TRANSIENTLY),
        _ProtocolErrorStream(),
        _FinalRaisesStream(),
    ],
    ids=["refusal", "provider_failed_transiently", "protocol_error", "adapter_stream_final"],
)
def test_stream_final_replays_every_error_that_concluded_the_input(stream: FakeStream) -> None:

    async def scenario() -> None:
        llm = llm_from_adapter(FakeAdapter(stream=stream), shared_backoff=fast_shared_backoff())
        async with llm.stream_one([UserMessage(content="hi")]) as handle:
            with pytest.raises(GenerationError) as first:
                await handle.final()
            with pytest.raises(GenerationError) as second:
                await handle.final()
        assert second.value is first.value

    run_with_timeout(scenario())


def test_stream_closes_on_context_exit() -> None:

    async def scenario() -> None:
        stream = FakeStream()
        llm = llm_from_adapter(FakeAdapter(stream=stream))
        async with llm.stream_one([UserMessage(content="hi")]) as handle:
            async for _item in handle:
                break
        assert stream.closed is True

    run_with_timeout(scenario())


def test_backoff_sleep_does_not_hold_the_permit() -> None:
    """The first input's backoff outlasts the test timeout, so the second input requires a released permit."""

    async def scenario() -> None:
        backoff_seconds = 10 * TEST_TIMEOUT_SECONDS
        adapter = FakeAdapter(
            scripted_requests=[TransientError("boom", retry_after_seconds=backoff_seconds)]
        )
        shared_backoff = fast_shared_backoff(
            max_concurrent_requests=1,
            max_wait_seconds=backoff_seconds,
        )
        llm = llm_from_adapter(
            adapter,
            shared_backoff=shared_backoff,
            max_requests=2,
        )
        first_task = asyncio.create_task(llm.generate_one([UserMessage(content="a")]))
        await yield_until(lambda: adapter.bound_adapters[0].open_count == 1)
        second = await llm.generate_one([UserMessage(content="b")])
        assert second.output == "ok"
        _ = first_task.cancel()
        await asyncio.gather(first_task, return_exceptions=True)

    run_with_timeout(scenario())


def test_stream_protocol_error_raises_retry_unavailable_and_releases_the_permit() -> None:

    async def scenario() -> None:
        stream = _ProtocolErrorStream()
        stream._usage_reported = USAGE_STREAM
        shared_backoff = fast_shared_backoff(max_concurrent_requests=1)
        llm = llm_from_adapter(FakeAdapter(stream=stream), shared_backoff=shared_backoff)
        async with llm.stream_one([UserMessage(content="hi")]) as handle:
            with pytest.raises(GenerationError) as raised:
                await handle.final()
            assert raised.value.record.kind == "retry_unavailable_error"
            assert raised.value.usage == USAGE_STREAM
            assert stream.closed is True
            async with shared_backoff.admitted(budget_seconds=1.0):
                pass

    run_with_timeout(scenario())


def test_stream_releases_its_permit_when_exhausted() -> None:

    async def scenario() -> None:
        shared_backoff = fast_shared_backoff(max_concurrent_requests=1)
        llm = llm_from_adapter(FakeAdapter(), shared_backoff=shared_backoff)
        async with llm.stream_one([UserMessage(content="hi")]) as handle:
            async for _item in handle:
                pass
            async with shared_backoff.admitted(budget_seconds=1.0):
                pass

    run_with_timeout(scenario())


def test_a_rate_limited_stream_open_pauses_the_rate_limit_quota_and_the_retry_succeeds() -> None:

    async def scenario() -> None:
        adapter = FakeAdapter(
            scripted_requests=[
                TransientError("rate limited", retry_after_seconds=0.001, pauses_quota=True)
            ]
        )
        shared_backoff = fast_shared_backoff()
        llm = llm_from_adapter(adapter, shared_backoff=shared_backoff)
        async with llm.stream_one([UserMessage(content="hi")]) as handle:
            generation = await handle.final()
        # Only a pausing RequestFailure moves _pause_until off the sentinel, so this is the open's failure arriving.
        assert shared_backoff._pause_until != _NEVER
        assert generation.output == "ok"
        assert len(generation.request_history.records) == 2

    run_with_timeout(scenario())


def test_adapter_factory_coerces_system_prompt_parts_to_a_tuple() -> None:
    parts = [TextPart(text="stable", cache_breakpoint=True), TextPart(text="context")]
    llm = llm_from_adapter(FakeAdapter(), system_prompt=parts)
    parts.clear()
    assert llm.binding.system_prompt == (
        TextPart(text="stable", cache_breakpoint=True),
        TextPart(text="context"),
    )


def test_adapter_factory_rejects_an_empty_system_prompt_parts_sequence() -> None:
    with pytest.raises(ValueError, match="empty"):
        _ = llm_from_adapter(FakeAdapter(), system_prompt=[])


@pytest.mark.parametrize("settled_requests", [1, 0])
def test_a_deadline_expiring_mid_request_counts_the_request_it_cut_off(
    settled_requests: int,
) -> None:

    async def scenario() -> None:
        adapter = FakeAdapter(
            scripted_requests=[TransientError("settled request")] * settled_requests,
            # 1-based, so the request that hangs is the one after the settled ones.
            hang_from_open=settled_requests + 1,
        )
        llm = llm_from_adapter(adapter, shared_backoff=fast_shared_backoff())
        with pytest.raises(GenerationError) as raised:
            await llm.generate_one([UserMessage(content="hi")], timeout_seconds=0.02)
        timed_out = raised.value
        assert len(timed_out.request_history.records) == settled_requests + 1
        assert timed_out.request_history.records[-1].kind == "cut_off"
        assert timed_out.request_history.records[-1].billing is None
        assert timed_out.usage == ZERO_USAGE
        assert str(timed_out) == ""

    run_with_timeout(scenario())


def test_a_deadline_expiring_before_admission_reports_no_requests() -> None:

    async def scenario() -> None:
        adapter = FakeAdapter(hang_from_open=1)
        llm = llm_from_adapter(
            adapter, shared_backoff=fast_shared_backoff(max_concurrent_requests=1)
        )
        holder = asyncio.create_task(llm.generate_one([UserMessage(content="held")]))
        _ = await adapter.bound_adapters[0].hang_reached.wait()
        with pytest.raises(GenerationError) as raised:
            await llm.generate_one([UserMessage(content="queued")], timeout_seconds=0.02)
        timed_out = raised.value
        assert timed_out.request_history.records == ()
        assert timed_out.usage == ZERO_USAGE
        _ = holder.cancel()
        await asyncio.gather(holder, return_exceptions=True)

    run_with_timeout(scenario())


def test_an_outer_cancellation_inside_the_deadline_stays_a_cancellation() -> None:
    """The input's deadline remains far from expiration when the caller cancels."""

    async def scenario() -> None:
        adapter = FakeAdapter(hang_from_open=1)
        llm = llm_from_adapter(adapter, shared_backoff=fast_shared_backoff())
        call = asyncio.create_task(
            llm.generate_one([UserMessage(content="hi")], timeout_seconds=30.0)
        )
        _ = await adapter.bound_adapters[0].hang_reached.wait()
        _ = call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        assert call.cancelled()

    run_with_timeout(scenario())


def test_a_batch_item_spends_no_budget_waiting_for_a_permit() -> None:

    async def scenario() -> None:
        """Queue a 0.02-second request behind a 0.04-second wait to exceed the final input's budget."""
        adapter = FakeAdapter(echo=True, open_seconds=0.02)
        shared_backoff = fast_shared_backoff(max_concurrent_requests=1)
        llm = llm_from_adapter(adapter, shared_backoff=shared_backoff)
        results = await llm.generate_many(
            [[UserMessage(content=str(index))] for index in range(3)],
            max_working_seconds_per_input=0.05,
        )
        assert _outputs(results) == ["0", "1", "2"]

    run_with_timeout(scenario())


def test_a_working_time_deadline_runs_only_between_admission_and_the_next_wait() -> None:
    """Rescheduling expiration to 4 seconds simulates 6 seconds of work."""

    async def scenario() -> None:
        deadline = WorkingTimeDeadline(10.0)
        async with deadline.scope:
            loop = asyncio.get_running_loop()
            deadline.suspend_until_admitted()
            assert deadline.scope.when() is None
            deadline.resume_on_admission()
            first_expiry = deadline.scope.when()
            assert first_expiry is not None
            assert 9.0 < first_expiry - loop.time() <= 10.0
            deadline.scope.reschedule(loop.time() + 4.0)
            deadline.suspend_until_admitted()
            assert deadline.scope.when() is None
            deadline.resume_on_admission()
            second_expiry = deadline.scope.when()
            assert second_expiry is not None
            assert 3.0 < second_expiry - loop.time() <= 4.0

    run_with_timeout(scenario())


def test_a_working_time_deadline_without_a_budget_never_expires() -> None:

    async def scenario() -> None:
        deadline = WorkingTimeDeadline(None)
        async with deadline.scope:
            deadline.suspend_until_admitted()
            assert deadline.scope.when() is None
            deadline.resume_on_admission()
            assert deadline.scope.when() is None

    run_with_timeout(scenario())


def test_a_batch_item_retains_its_remaining_budget_across_a_retry() -> None:

    async def scenario() -> None:
        adapter = FakeAdapter(
            echo=True,
            open_seconds=0.15,
            scripted_requests=[TransientError("try again")],
        )
        llm = llm_from_adapter(adapter, shared_backoff=fast_shared_backoff())
        with pytest.raises(GenerationError) as raised:
            await llm.generate_many(
                [[UserMessage(content="retries")]], max_working_seconds_per_input=0.25
            )
        assert raised.value.record.kind == "timed_out_error"
        assert len(raised.value.request_history.records) == 2

    run_with_timeout(scenario())


def test_a_stream_deadline_raises_and_leaves_abandoned_unset() -> None:
    """Returning abandonment beside the raised error would record one input twice."""

    async def scenario() -> None:
        llm = llm_from_adapter(FakeAdapter(hang_from_open=1), shared_backoff=fast_shared_backoff())
        handle = llm.stream_one([UserMessage(content="hi")], timeout_seconds=0.02)
        with pytest.raises(GenerationError):
            async with handle:
                pass
        assert handle.abandoned is None

    run_with_timeout(scenario())


def test_a_stream_deadline_expiring_mid_items_raises() -> None:

    async def scenario() -> None:
        llm = llm_from_adapter(
            FakeAdapter(stream=HangsAfterFirstItemStream()),
            shared_backoff=fast_shared_backoff(),
        )
        handle = llm.stream_one([UserMessage(content="hi")], timeout_seconds=0.02)
        seen: list[StreamItem] = []

        async def drain() -> None:
            """Append items as they arrive because a comprehension loses its list on cancellation."""
            async with handle:
                async for item in handle:
                    seen.append(item)  # noqa: PERF401

        with pytest.raises(GenerationError):
            await drain()
        assert seen, "the items delivered before the deadline stay delivered"
        assert handle.abandoned is None

    run_with_timeout(scenario())


def test_a_stream_deadline_stops_at_the_inputs_outcome() -> None:

    async def scenario() -> None:
        llm = llm_from_adapter(FakeAdapter(), shared_backoff=fast_shared_backoff())
        handle = llm.stream_one([UserMessage(content="hi")], timeout_seconds=0.02)
        async with handle:
            generation = await handle.final()
            await asyncio.sleep(0.04)
        assert generation.output == "ok"
        assert handle.abandoned is None

    run_with_timeout(scenario())


def test_a_stream_deadline_stops_at_an_outcome_an_item_pull_raised() -> None:

    async def scenario() -> None:
        llm = llm_from_adapter(
            FakeAdapter(stream=_FailsAfterFirstItemStream()),
            shared_backoff=fast_shared_backoff(),
        )
        handle = llm.stream_one([UserMessage(content="hi")], timeout_seconds=0.02)
        async with handle:
            with pytest.raises(GenerationError):
                async for _ in handle:
                    pass
            await asyncio.sleep(0.04)
        assert handle.abandoned is None

    run_with_timeout(scenario())


def test_a_failed_stream_entry_leaves_no_armed_deadline() -> None:

    async def scenario() -> None:
        adapter = FakeAdapter(rejected_messages=[RejectedMessages(error_text="no")])
        llm = llm_from_adapter(adapter, shared_backoff=fast_shared_backoff())
        handle = llm.stream_one([UserMessage(content="hi")], timeout_seconds=0.02)
        with pytest.raises(GenerationError):
            async with handle:
                pass
        # Outlast the deadline the failed entry opened. A leaked timer cancels this sleep.
        await asyncio.sleep(0.04)

    run_with_timeout(scenario())


def test_no_deadline_lets_a_callers_own_scope_expire() -> None:

    async def scenario() -> None:
        adapter = FakeAdapter(hang_from_open=1)
        llm = llm_from_adapter(adapter, shared_backoff=fast_shared_backoff())
        with pytest.raises(TimeoutError):
            await time_out_when(
                llm.generate_one([UserMessage(content="hi")]),
                adapter.bound_adapters[0].hang_reached.is_set,
            )

    run_with_timeout(scenario())
