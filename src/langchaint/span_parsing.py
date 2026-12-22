"""Parse OTel chat and execute_tool span attributes, and convert supported chat values into langchaint values."""

import json
from importlib.resources import files
from typing import Annotated, Literal

import jsonschema
from pydantic import (
    AfterValidator,
    Base64UrlBytes,
    BaseModel,
    Field,
    FiniteFloat,
    TypeAdapter,
    ValidationError,
    model_validator,
)
from pydantic_core import PydanticCustomError

from langchaint.common.checked_copy import CheckedCopyModel
from langchaint.common.messages import (
    AssistantMessage,
    AudioPart,
    ContentPart,
    ImagePart,
    ImageUrlPart,
    JsonValue,
    Message,
    MessageContent,
    TextPart,
    ToolCall,
    ToolMessage,
    UserMessage,
    _is_object_dict,
)
from langchaint.generation.llm import LLM, GenerationInput
from langchaint.tools import ToolManager, ToolSchema

OPERATION_NAME = "gen_ai.operation.name"
SYSTEM_INSTRUCTIONS = "gen_ai.system_instructions"
TOOL_DEFINITIONS = "gen_ai.tool.definitions"
INPUT_MESSAGES = "gen_ai.input.messages"
OUTPUT_MESSAGES = "gen_ai.output.messages"

type StringTuple = Annotated[tuple[str, ...], Field(strict=False)]

_SPAN_ATTRIBUTES_ADAPTER: TypeAdapter[dict[str, JsonValue]] = TypeAdapter(dict[str, JsonValue])
_BASE64_BYTES_ADAPTER: TypeAdapter[Base64UrlBytes] = TypeAdapter(Base64UrlBytes)
_JSON_VALUE_ADAPTER: TypeAdapter[JsonValue] = TypeAdapter(JsonValue)
_STRUCTURED_ATTRIBUTE_NAMES = TypeAdapter(frozenset[str]).validate_json(
    files("langchaint").joinpath("_semconv_genai_structured_attributes.json").read_text()
)
_DRAFT_07_METASCHEMA_VALIDATOR = jsonschema.Draft7Validator(
    jsonschema.Draft7Validator.META_SCHEMA,
    format_checker=jsonschema.Draft7Validator.FORMAT_CHECKER,
)


def _decode_semconv_attribute(name: str, value: JsonValue) -> object:
    """Parse a structured attribute's JSON text and reject non-finite numbers.

    The destination field validates the rest of the parsed value.
    """
    if name not in _STRUCTURED_ATTRIBUTE_NAMES or not isinstance(value, str):
        return value
    return _JSON_VALUE_ADAPTER.validate_json(value)


class _OtelSpan(CheckedCopyModel):
    unused_attributes: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _partition_span_attributes(cls, input_value: object) -> object:
        aliases = {field.alias for field in cls.model_fields.values() if field.alias is not None}
        span_attributes = _SPAN_ATTRIBUTES_ADAPTER.validate_python(input_value)
        unused_attributes: dict[str, object] = {}
        parsed_attributes: dict[str, object] = {"unused_attributes": unused_attributes}
        for name, value in span_attributes.items():
            decoded = _decode_semconv_attribute(name, value)
            if name not in aliases:
                unused_attributes[name] = decoded
                continue
            if value is None:
                raise ValueError(f"a present OTel attribute cannot be null: {name}")
            if decoded is None and name in (
                SYSTEM_INSTRUCTIONS,
                TOOL_DEFINITIONS,
                INPUT_MESSAGES,
                OUTPUT_MESSAGES,
            ):
                raise ValueError(f"{name} must contain an array")
            parsed_attributes[name] = decoded
        return parsed_attributes


def _validate_draft_07_schema(value: JsonValue) -> JsonValue:
    if not _DRAFT_07_METASCHEMA_VALIDATOR.is_valid(value):
        raise PydanticCustomError(
            "json_schema", "parameters must be a JSON Schema draft-07 document"
        )
    return value


type Draft7Schema = Annotated[JsonValue, AfterValidator(_validate_draft_07_schema)]


class OtelStructuredModel(CheckedCopyModel):
    """An OTel object with undeclared JSON properties retained in `additional_properties`.

    Raw properties named `additional_properties` remain inside `additional_properties`.
    Property names must be strings.
    Present declared properties cannot be `None` unless the OTel schema accepts any JSON value for them.
    """

    additional_properties: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _partition_additional_properties(cls, input_value: object) -> object:
        if not _is_object_dict(input_value):
            raise PydanticCustomError(
                "otel_structured_object", "an OTel structured value must be an object"
            )
        declared_values: dict[str, object] = {}
        for name, field in cls.model_fields.items():
            if name == "additional_properties" or name not in input_value:
                continue
            value = input_value[name]
            if value is None and field.annotation is not JsonValue:
                raise PydanticCustomError(
                    "otel_null_property",
                    "a present OTel property cannot be null: {property_name}",
                    {"property_name": name},
                )
            declared_values[name] = value
        declared_values["additional_properties"] = {
            key: value for key, value in input_value.items() if key not in declared_values
        }
        return declared_values


class OtelTextPart(OtelStructuredModel):
    """An OTel text part."""

    type: Literal["text"]
    content: str | None = None


class OtelBlobPart(OtelStructuredModel):
    """An OTel blob part."""

    type: Literal["blob"]
    modality: str | None = None
    content: str | None = None
    mime_type: str | None = None


class OtelFilePart(OtelStructuredModel):
    """An OTel file part."""

    type: Literal["file"]
    modality: str | None = None
    file_id: str | None = None
    mime_type: str | None = None


class OtelUriPart(OtelStructuredModel):
    """An OTel URI part."""

    type: Literal["uri"]
    modality: str | None = None
    uri: str | None = None
    mime_type: str | None = None


class OtelReasoningPart(OtelStructuredModel):
    """An OTel reasoning part."""

    type: Literal["reasoning"]
    content: str | None = None


class OtelTranscriptionPart(OtelStructuredModel):
    """An OTel transcript of spoken audio."""

    type: Literal["transcription"]
    content: str | None = None


class OtelCompactionPart(OtelStructuredModel):
    """An OTel compaction part."""

    type: Literal["compaction"]
    id: str | None = None
    content: str | None = None


class OtelToolCallPart(OtelStructuredModel):
    """An OTel tool call part. Replay requires recorded arguments, including explicit JSON null."""

    type: Literal["tool_call"]
    name: str | None = None
    id: str | None = None
    arguments: JsonValue = None


class OtelToolCallResponsePart(OtelStructuredModel):
    """An OTel tool response part.

    `is_error` is langchaint's extension that records `ToolMessage.is_error`.
    Converting to `ToolMessage` requires a boolean `is_error`.
    """

    type: Literal["tool_call_response"]
    response: JsonValue = None
    id: str | None = None
    is_error: JsonValue = False


class OtelOtherObject(OtelStructuredModel):
    """An OTel object for a type semantic conventions do not document.

    Covers message parts, system instruction parts, tool definitions, and objects nested in server tool call parts.
    `type_original` carries the provider's wire discriminator or type name.
    """

    type: Literal["_OTHER"]
    type_original: str


class OtelGenericObject(OtelStructuredModel):
    """An OTel object for provider-defined data and structured-value fallback.

    The fallback covers message parts, system instruction parts, and objects nested in server tool call parts.
    """

    type: str


def _exclude_types(*reserved: str) -> AfterValidator:
    def validate[T: OtelGenericObject | OtelGenericTool](value: T) -> T:
        if value.type in reserved:
            raise ValueError(f"{value.type!r} must satisfy its OTel definition")
        return value

    return AfterValidator(validate)


type _OtelServerToolObject = Annotated[
    OtelOtherObject | Annotated[OtelGenericObject, _exclude_types("_OTHER")],
    Field(union_mode="left_to_right"),
]


class OtelServerToolCallPart(OtelStructuredModel):
    """An OTel server tool call part."""

    type: Literal["server_tool_call"]
    name: str | None = None
    server_tool_call: _OtelServerToolObject | None = None
    id: str | None = None


class OtelServerToolCallResponsePart(OtelStructuredModel):
    """An OTel server tool response part."""

    type: Literal["server_tool_call_response"]
    server_tool_call_response: _OtelServerToolObject | None = None
    id: str | None = None


type OtelMessagePart = Annotated[
    OtelTextPart
    | OtelToolCallPart
    | OtelToolCallResponsePart
    | OtelServerToolCallPart
    | OtelServerToolCallResponsePart
    | OtelBlobPart
    | OtelFilePart
    | OtelUriPart
    | OtelReasoningPart
    | OtelTranscriptionPart
    | OtelCompactionPart
    | OtelOtherObject
    | Annotated[
        OtelGenericObject,
        _exclude_types(
            "text",
            "tool_call",
            "tool_call_response",
            "server_tool_call",
            "server_tool_call_response",
            "blob",
            "file",
            "uri",
            "reasoning",
            "transcription",
            "compaction",
            "_OTHER",
        ),
    ],
    Field(union_mode="left_to_right"),
]
type OtelSystemInstructionPart = Annotated[
    OtelTextPart
    | OtelOtherObject
    | Annotated[OtelGenericObject, _exclude_types("text", "_OTHER")],
    Field(union_mode="left_to_right"),
]


class OtelInputMessage(OtelStructuredModel):
    """An OTel input message that accepts provider-defined roles."""

    role: str | None = None
    parts: tuple[OtelMessagePart, ...] | None = Field(default=None, strict=False)
    name: str | None = None


class OtelOutputMessage(OtelStructuredModel):
    """An OTel output message that accepts provider-defined roles and finish reasons."""

    role: str | None = None
    parts: tuple[OtelMessagePart, ...] | None = Field(default=None, strict=False)
    finish_reason: str | None = None
    name: str | None = None


class OtelFunctionTool(OtelStructuredModel):
    """An OTel function definition with optional draft-07 JSON Schema parameters."""

    type: Literal["function"] = "function"
    name: str | None = None
    description: str | None = None
    parameters: Draft7Schema | None = None


class OtelGenericTool(OtelStructuredModel):
    """A fallback OTel tool definition."""

    type: str
    name: str | None = None


# The OTel schema requires `type`, but OpenLLMetry omits it on tool definitions.
# `OtelFunctionTool.type` defaults to `"function"` so those definitions convert.
type OtelToolDefinition = Annotated[
    OtelFunctionTool
    | OtelOtherObject
    | Annotated[OtelGenericTool, _exclude_types("function", "_OTHER")],
    Field(union_mode="left_to_right"),
]

_MESSAGE_PARTS_ADAPTER: TypeAdapter[tuple[OtelMessagePart, ...]] = TypeAdapter(
    tuple[OtelMessagePart, ...]
)


class OtelChatSpan(_OtelSpan):
    """Chat attributes from the committed OTel convention snapshot.

    Fields ending in `_ref` hold URIs identifying content in external storage.
    Parsing preserves these strings without fetching the content.
    Conversions require an inline value for any referenced content they use.
    """

    operation_name: Literal["chat"] = Field(alias=OPERATION_NAME)
    error_type: str | None = Field(default=None, alias="error.type")
    conversation_compacted: bool | None = Field(
        default=None, alias="gen_ai.conversation.compacted"
    )
    conversation_id: str | None = Field(default=None, alias="gen_ai.conversation.id")
    input_messages: tuple[OtelInputMessage, ...] | None = Field(
        default=None, alias=INPUT_MESSAGES, strict=False
    )
    input_messages_ref: str | None = Field(default=None, alias="gen_ai.input.messages_ref")
    output_messages: tuple[OtelOutputMessage, ...] | None = Field(
        default=None, alias=OUTPUT_MESSAGES, strict=False
    )
    output_messages_ref: str | None = Field(default=None, alias="gen_ai.output.messages_ref")
    output_type: str | None = Field(default=None, alias="gen_ai.output.type")
    prompt_name: str | None = Field(default=None, alias="gen_ai.prompt.name")
    prompt_variables: dict[str, JsonValue] = Field(
        default_factory=dict, alias="gen_ai.prompt.variables"
    )
    prompt_variables_ref: str | None = Field(default=None, alias="gen_ai.prompt.variables_ref")
    prompt_version: str | None = Field(default=None, alias="gen_ai.prompt.version")
    provider_name: str | None = Field(default=None, alias="gen_ai.provider.name")
    request_choice_count: int | None = Field(default=None, alias="gen_ai.request.choice.count")
    request_frequency_penalty: FiniteFloat | None = Field(
        default=None, alias="gen_ai.request.frequency_penalty"
    )
    request_max_tokens: int | None = Field(default=None, alias="gen_ai.request.max_tokens")
    request_model: str | None = Field(default=None, alias="gen_ai.request.model")
    request_presence_penalty: FiniteFloat | None = Field(
        default=None, alias="gen_ai.request.presence_penalty"
    )
    request_previous_response_id: str | None = Field(
        default=None, alias="gen_ai.request.previous_response.id"
    )
    request_reasoning_level: str | None = Field(
        default=None, alias="gen_ai.request.reasoning.level"
    )
    request_seed: int | None = Field(default=None, alias="gen_ai.request.seed")
    request_service_tier: str | None = Field(default=None, alias="gen_ai.request.service_tier")
    request_stop_sequences: StringTuple | None = Field(
        default=None, alias="gen_ai.request.stop_sequences"
    )
    request_stream: bool | None = Field(default=None, alias="gen_ai.request.stream")
    request_temperature: FiniteFloat | None = Field(
        default=None, alias="gen_ai.request.temperature"
    )
    request_top_k: int | None = Field(default=None, alias="gen_ai.request.top_k")
    request_top_p: FiniteFloat | None = Field(default=None, alias="gen_ai.request.top_p")
    response_finish_reasons: StringTuple | None = Field(
        default=None, alias="gen_ai.response.finish_reasons"
    )
    response_id: str | None = Field(default=None, alias="gen_ai.response.id")
    response_model: str | None = Field(default=None, alias="gen_ai.response.model")
    response_service_tier: str | None = Field(default=None, alias="gen_ai.response.service_tier")
    response_time_to_first_chunk: FiniteFloat | None = Field(
        default=None, alias="gen_ai.response.time_to_first_chunk"
    )
    system_instructions: tuple[OtelSystemInstructionPart, ...] | None = Field(
        default=None, alias=SYSTEM_INSTRUCTIONS, strict=False
    )
    system_instructions_ref: str | None = Field(
        default=None, alias="gen_ai.system_instructions_ref"
    )
    tool_definitions: tuple[OtelToolDefinition, ...] | None = Field(
        default=None, alias=TOOL_DEFINITIONS, strict=False
    )
    tool_definitions_ref: str | None = Field(default=None, alias="gen_ai.tool.definitions_ref")
    usage_audio_cache_read_input_tokens: int | None = Field(
        default=None, alias="gen_ai.usage.audio.cache_read.input_tokens"
    )
    usage_audio_input_tokens: int | None = Field(
        default=None, alias="gen_ai.usage.audio.input_tokens"
    )
    usage_audio_output_tokens: int | None = Field(
        default=None, alias="gen_ai.usage.audio.output_tokens"
    )
    usage_cache_read_input_tokens: int | None = Field(
        default=None, alias="gen_ai.usage.cache_read.input_tokens"
    )
    usage_cache_write_input_tokens: int | None = Field(
        default=None, alias="gen_ai.usage.cache_write.input_tokens"
    )
    usage_image_cache_read_input_tokens: int | None = Field(
        default=None, alias="gen_ai.usage.image.cache_read.input_tokens"
    )
    usage_image_input_tokens: int | None = Field(
        default=None, alias="gen_ai.usage.image.input_tokens"
    )
    usage_image_output_tokens: int | None = Field(
        default=None, alias="gen_ai.usage.image.output_tokens"
    )
    usage_input_tokens: int | None = Field(default=None, alias="gen_ai.usage.input_tokens")
    usage_output_tokens: int | None = Field(default=None, alias="gen_ai.usage.output_tokens")
    usage_reasoning_output_tokens: int | None = Field(
        default=None, alias="gen_ai.usage.reasoning.output_tokens"
    )
    usage_text_cache_read_input_tokens: int | None = Field(
        default=None, alias="gen_ai.usage.text.cache_read.input_tokens"
    )
    usage_text_input_tokens: int | None = Field(
        default=None, alias="gen_ai.usage.text.input_tokens"
    )
    usage_text_output_tokens: int | None = Field(
        default=None, alias="gen_ai.usage.text.output_tokens"
    )
    server_address: str | None = Field(default=None, alias="server.address")
    server_port: int | None = Field(default=None, alias="server.port")
    aws_bedrock_guardrail_id: str | None = Field(default=None, alias="aws.bedrock.guardrail.id")
    aws_bedrock_knowledge_base_id: str | None = Field(
        default=None, alias="aws.bedrock.knowledge_base.id"
    )
    azure_resource_provider_namespace: str | None = Field(
        default=None, alias="azure.resource_provider.namespace"
    )
    openai_api_type: str | None = Field(default=None, alias="openai.api.type")
    openai_response_system_fingerprint: str | None = Field(
        default=None, alias="openai.response.system_fingerprint"
    )


def _require_boolean_is_error(part: OtelToolCallResponsePart) -> OtelToolCallResponsePart:
    if not isinstance(part.is_error, bool):
        raise PydanticCustomError("otel_tool_result", "is_error must be a boolean")
    return part


type OtelToolCallResult = Annotated[
    Annotated[OtelToolCallResponsePart, AfterValidator(_require_boolean_is_error)] | JsonValue,
    Field(union_mode="left_to_right"),
]


class OtelExecuteToolSpan(_OtelSpan):
    """Execute-tool attributes from the committed OTel convention snapshot.

    Fields ending in `_ref` preserve external content URIs without fetching them.
    `tool_call_arguments` and `tool_call_result` accept any JSON value.
    A valid `tool_call_response` with a boolean or absent `is_error` parses as `OtelToolCallResponsePart`.
    Other results retain their JSON structure, including the `parts` array recorded by `OtelObserver`.
    `OtelObserver` records arguments that are not an object, such as argument text that is not JSON.
    `model_fields_set` distinguishes an absent attribute from recorded JSON text `"null"`, which parses as `None`.
    A raw `None` attribute is invalid.
    """

    operation_name: Literal["execute_tool"] = Field(alias=OPERATION_NAME)
    error_type: str | None = Field(default=None, alias="error.type")
    agent_name: str | None = Field(default=None, alias="gen_ai.agent.name")
    conversation_id: str | None = Field(default=None, alias="gen_ai.conversation.id")
    tool_call_arguments: JsonValue = Field(default=None, alias="gen_ai.tool.call.arguments")
    tool_call_arguments_ref: str | None = Field(
        default=None, alias="gen_ai.tool.call.arguments_ref"
    )
    tool_call_id: str | None = Field(default=None, alias="gen_ai.tool.call.id")
    tool_call_result: OtelToolCallResult = Field(default=None, alias="gen_ai.tool.call.result")
    tool_call_result_ref: str | None = Field(default=None, alias="gen_ai.tool.call.result_ref")
    tool_description: str | None = Field(default=None, alias="gen_ai.tool.description")
    tool_name: str | None = Field(default=None, alias="gen_ai.tool.name")
    tool_type: str | None = Field(default=None, alias="gen_ai.tool.type")


class OtelToLangchaintConversionError(ValueError):
    """A valid OTel value has no lossless langchaint representation."""


def parse_otel_chat(span_attributes: dict[str, JsonValue]) -> OtelChatSpan:
    """Parse one deserialized OTel chat span attribute dictionary.

    `parse_otel_chat` does not parse span metadata.
    Decoded JSON strings preserve values without preserving their original formatting.

    Args:
        span_attributes: The deserialized chat span attributes.

    Raises:
        pydantic.ValidationError: A standard attribute is malformed or the operation is not `chat`.
    """
    return OtelChatSpan.model_validate(span_attributes)


def parse_otel_execute_tool(span_attributes: dict[str, JsonValue]) -> OtelExecuteToolSpan:
    """Parse one deserialized OTel execute_tool span attribute dictionary.

    `parse_otel_execute_tool` does not parse span metadata.
    Decoded JSON strings preserve values without preserving their original formatting.

    Args:
        span_attributes: The deserialized execute_tool span attributes.

    Raises:
        pydantic.ValidationError: A standard attribute is malformed or the operation is not `execute_tool`.
    """
    return OtelExecuteToolSpan.model_validate(span_attributes)


def _text_part_from_otel(part: OtelTextPart) -> TextPart:
    _require_no_additional_properties(part)
    if part.content is None:
        raise _unsupported(part, "text without content")
    return TextPart(text=part.content)


def _system_prompt_from_parts(
    system_prompt_parts: tuple[OtelMessagePart, ...],
) -> tuple[TextPart, ...]:
    """Convert supported OTel system instructions into langchaint text parts."""
    converted: list[TextPart] = []
    for part in system_prompt_parts:
        if not isinstance(part, OtelTextPart):
            raise _unsupported(part, "system instruction type")
        converted.append(_text_part_from_otel(part))
    return tuple(converted)


def _require_inline_content(attribute_name: str, content: object, reference: str | None) -> None:
    if content is None and reference is not None:
        raise _attribute_conversion_error(
            f"{attribute_name}_ref", f"requires inline {attribute_name} for conversion"
        )


def system_prompt_from_otel(
    otel_chat_span: OtelChatSpan,
) -> tuple[TextPart, ...] | None:
    """Convert the system prompt from one parsed OTel chat span.

    Args:
        otel_chat_span: The parsed OTel chat span attributes.

    Returns:
        The converted text parts, or `None` when the span has no system prompt.

    Raises:
        OtelToLangchaintConversionError: The system prompt has no lossless langchaint representation.
        OtelToLangchaintConversionError: Input messages or system instructions are available only by reference.
    """
    system_prompt, _ = _split_system_prompt(otel_chat_span, require_system_prompt=True)
    return system_prompt


def _split_system_prompt(
    otel_chat_span: OtelChatSpan,
    *,
    require_system_prompt: bool,
) -> tuple[tuple[TextPart, ...] | None, tuple[OtelInputMessage, ...]]:
    """Convert the system prompt and return it with the input messages that remain."""
    _require_inline_content(
        INPUT_MESSAGES, otel_chat_span.input_messages, otel_chat_span.input_messages_ref
    )
    input_messages = otel_chat_span.input_messages or ()
    system_message_count = sum(message.role == "system" for message in input_messages)
    if require_system_prompt or system_message_count:
        _require_inline_content(
            SYSTEM_INSTRUCTIONS,
            otel_chat_span.system_instructions,
            otel_chat_span.system_instructions_ref,
        )
    if system_message_count == 0:
        if require_system_prompt and otel_chat_span.system_instructions:
            return _system_prompt_from_parts(otel_chat_span.system_instructions), input_messages
        return None, input_messages
    if otel_chat_span.system_instructions:
        raise OtelToLangchaintConversionError(
            f"{SYSTEM_INSTRUCTIONS} and an {INPUT_MESSAGES} role='system' message both provide the system prompt"
        )
    if system_message_count > 1:
        raise _attribute_conversion_error(
            INPUT_MESSAGES, "contains multiple role='system' messages"
        )
    if input_messages[0].role != "system":
        raise _attribute_conversion_error(
            INPUT_MESSAGES, "contains a role='system' message after the first message"
        )
    system_message = input_messages[0]
    _require_message_metadata(system_message)
    if not system_message.parts:
        raise _attribute_conversion_error(
            INPUT_MESSAGES, "contains a role='system' message without parts"
        )
    return _system_prompt_from_parts(system_message.parts), input_messages[1:]


def tool_schemas_from_otel(otel_chat_span: OtelChatSpan) -> tuple[ToolSchema, ...] | None:
    """Convert tool definitions from one parsed OTel chat span.

    Args:
        otel_chat_span: The parsed OTel chat span attributes.

    Returns:
        The converted tool schemas, or `None` when the span has no tool definitions.

    Raises:
        OtelToLangchaintConversionError: A tool definition has no lossless langchaint representation.
        OtelToLangchaintConversionError: Tool definitions are available only by reference.
    """
    tool_definitions = otel_chat_span.tool_definitions
    _require_inline_content(
        TOOL_DEFINITIONS, tool_definitions, otel_chat_span.tool_definitions_ref
    )
    if tool_definitions is None:
        return None
    converted: list[ToolSchema] = []
    for definition in tool_definitions:
        if not isinstance(definition, OtelFunctionTool):
            raise _unsupported(definition, "tool definition type")
        _require_no_additional_properties(definition)
        if definition.name is None:
            raise _unsupported(definition, "function definition without name")
        if not isinstance(definition.parameters, dict):
            raise _unsupported(
                definition,
                "function definition whose parameters are absent or not a schema object",
            )
        converted.append(
            ToolSchema(
                name=definition.name,
                description=definition.description,
                args_schema=definition.parameters,
            )
        )
    return tuple(converted)


def generation_input_from_otel(
    otel_chat_span: OtelChatSpan,
) -> GenerationInput:
    """Convert one parsed OTel chat span into one langchaint generation input.

    Args:
        otel_chat_span: The parsed OTel chat span attributes.

    Raises:
        OtelToLangchaintConversionError: An input value has no lossless langchaint representation.
        OtelToLangchaintConversionError: Input messages are available only by reference.
            A system message also requires inline instructions when `system_instructions_ref` is present.
    """
    _, input_messages = _split_system_prompt(otel_chat_span, require_system_prompt=False)
    return tuple(_message_from_otel(message) for message in input_messages)


def _assistant_message_from_output(message: OtelOutputMessage) -> AssistantMessage:
    """Convert one output message, preserving complete text-part boundaries."""
    _require_message_metadata(message)
    if message.role != "assistant":
        raise _unsupported(message, "output message role")
    return AssistantMessage(
        content=tuple(map(_assistant_part_from_otel, _require_message_parts(message)))
    )


def output_messages_from_otel(
    otel_chat_span: OtelChatSpan,
) -> tuple[AssistantMessage, ...] | None:
    """Convert every output message from one parsed OTel chat span.

    Entry `i` converts `otel_chat_span.output_messages[i]`, whose `finish_reason` stays on the parsed span.
    No finish reason, provider name, or model is required.

    Args:
        otel_chat_span: The parsed OTel chat span attributes.

    Returns:
        The converted output messages, or `None` when the span has no output messages.

    Raises:
        OtelToLangchaintConversionError: An output message has no lossless langchaint representation.
        OtelToLangchaintConversionError: Output messages are available only by reference.
    """
    output_messages = otel_chat_span.output_messages
    _require_inline_content(OUTPUT_MESSAGES, output_messages, otel_chat_span.output_messages_ref)
    if output_messages is None:
        return None
    return tuple(_assistant_message_from_output(message) for message in output_messages)


def llm_from_otel[OutputT: str | BaseModel, ToolManagerT: ToolManager | None](
    otel_chat_span: OtelChatSpan,
    *,
    llm: LLM[OutputT, ToolManagerT],
) -> LLM[OutputT, ToolManagerT]:
    """Reconstruct captured request settings with the configured model.

    OTel tool definitions contain schemas without executable Python functions.
    `llm.tool_manager` supplies executable Python functions.
    `llm.response_format` supplies the model class that `output_type="json"` omits.
    `tool_choice`, `parallel_tool_calls`, and `provider_executed_tools` carry over unchanged.
    `extra_body` and `automatic_cache_breakpoints` also carry over unchanged.

    Args:
        otel_chat_span: The parsed OTel chat span attributes.
        llm: The model that supplies the output type, tools, and admission configuration.
            Captured tool schemas must equal its tool schemas.
            Captured system prompt, token limit, reasoning level, and temperature replace its corresponding settings.

    Raises:
        ValueError: The provider name or model on `llm` differs from `otel_chat_span`.
        ValueError: A parsed binding field is invalid for the adapter.
        ValueError: The span lacks `gen_ai.request.max_tokens` and `llm` uses `AnthropicMessagesAdapter`.
        OtelToLangchaintConversionError: Captured configuration differs from caller-supplied objects.
        OtelToLangchaintConversionError: A captured value has no lossless langchaint representation.
        OtelToLangchaintConversionError: Input messages, system instructions, or tool definitions require external data.
        TypeError: The adapter does not support the reconstructed binding.
        pydantic.PydanticInvalidForJsonSchema: `llm.response_format` has no JSON schema.
        pydantic.PydanticUserError: `llm.response_format` is not fully defined.
    """
    if llm.adapter.provider_name != otel_chat_span.provider_name:
        raise ValueError(
            f"LLM provider_name {llm.adapter.provider_name!r} differs from parsed span provider_name {otel_chat_span.provider_name!r}"
        )
    if llm.adapter.model != otel_chat_span.request_model:
        raise ValueError(
            f"LLM model {llm.adapter.model!r} differs from parsed span model {otel_chat_span.request_model!r}"
        )
    system_prompt = system_prompt_from_otel(otel_chat_span)
    _require_matching_response_format(otel_chat_span.output_type, llm.response_format)
    captured_tool_schemas = tool_schemas_from_otel(otel_chat_span)
    caller_tool_schemas = llm.binding.tool_schemas
    if captured_tool_schemas is not None and captured_tool_schemas != caller_tool_schemas:
        raise OtelToLangchaintConversionError(
            f"{TOOL_DEFINITIONS} {otel_chat_span.tool_definitions!r} converts to {captured_tool_schemas!r}, which differs from caller tool schemas {caller_tool_schemas!r}"
        )
    return llm.bind(
        system_prompt=system_prompt,
        max_completion_tokens=otel_chat_span.request_max_tokens,
        reasoning_level=otel_chat_span.request_reasoning_level,
        temperature=otel_chat_span.request_temperature,
    )


def _supported_output_type(output_type: str | None) -> Literal["text", "json"]:
    """Return `output_type`, reading an absent value as `"text"`.

    Raises:
        OtelToLangchaintConversionError: `output_type` is neither `"text"` nor `"json"`.
    """
    match output_type:
        case None | "text":
            return "text"
        case "json":
            return "json"
        case _:
            raise OtelToLangchaintConversionError(
                f"gen_ai.output.type {output_type!r} is neither 'text' nor 'json'"
            )


def _require_matching_response_format(
    output_type: str | None, response_format: type[BaseModel] | type[str]
) -> None:
    selected_output_type = _supported_output_type(output_type)
    if selected_output_type == "json" and response_format is str:
        raise OtelToLangchaintConversionError(
            f"gen_ai.output.type {output_type!r} requires a pydantic.BaseModel response_format, got {response_format!r}"
        )
    if selected_output_type == "text" and response_format is not str:
        raise OtelToLangchaintConversionError(
            f"gen_ai.output.type {output_type!r} requires response_format=str, got {response_format!r}"
        )


def _message_from_otel(message: OtelInputMessage) -> Message:
    _require_message_metadata(message)
    match message.role:
        case "user":
            return UserMessage(
                content=tuple(map(_content_part_from_otel, _require_message_parts(message)))
            )
        case "assistant":
            return AssistantMessage(
                content=tuple(map(_assistant_part_from_otel, _require_message_parts(message)))
            )
        case "tool":
            return _tool_message_from_otel(message)
        case _:
            raise _unsupported(message, "input message role")


def _tool_message_from_otel(message: OtelInputMessage) -> ToolMessage:
    parts = _require_message_parts(message)
    if len(parts) != 1 or not isinstance(parts[0], OtelToolCallResponsePart):
        raise _unsupported(message, "tool message parts")
    part = parts[0]
    if part.id is None:
        raise _unsupported(part, "tool response without id")
    if not isinstance(part.is_error, bool):
        raise _unsupported(part, "non-boolean is_error")
    _require_no_additional_properties(part)
    if isinstance(part.response, str):
        content: MessageContent = part.response
    else:
        try:
            response_parts = _MESSAGE_PARTS_ADAPTER.validate_python(part.response)
        except ValidationError as error:
            raise _unsupported(part, "tool response value") from error
        content = tuple(map(_content_part_from_otel, response_parts))
    return ToolMessage(tool_call_id=part.id, content=content, is_error=part.is_error)


def _assistant_part_from_otel(part: OtelMessagePart) -> TextPart | ToolCall:
    if isinstance(part, OtelTextPart):
        return _text_part_from_otel(part)
    if isinstance(part, OtelToolCallPart):
        _require_no_additional_properties(part)
        if part.id is None:
            raise _unsupported(part, "tool call without id")
        if part.name is None:
            raise _unsupported(part, "tool call without name")
        if "arguments" not in part.model_fields_set:
            raise _unsupported(part, "tool call without arguments")
        # `OtelObserver` records argument text that is not JSON as a JSON string.
        # A string therefore records either that text or a JSON string, and determines no `args_json`.
        if isinstance(part.arguments, str):
            raise _unsupported(part, "string arguments")
        return ToolCall(
            id=part.id,
            name=part.name,
            args_json=json.dumps(part.arguments, allow_nan=False, separators=(",", ":")),
        )
    raise _unsupported(part, "assistant part type")


def _content_part_from_otel(part: OtelMessagePart) -> ContentPart:
    if isinstance(part, OtelTextPart):
        return _text_part_from_otel(part)
    _require_no_additional_properties(part)
    if isinstance(part, OtelBlobPart):
        if part.content is None:
            raise _unsupported(part, "blob without content")
        if part.mime_type is None:
            raise _unsupported(part, "blob without mime_type")
        try:
            data = _BASE64_BYTES_ADAPTER.validate_python(part.content)
        except ValidationError as error:
            raise OtelToLangchaintConversionError("blob content is not base64") from error
        if part.modality == "image":
            return ImagePart(data=data, media_type=part.mime_type)
        if part.modality == "audio":
            return AudioPart(data=data, media_type=part.mime_type)
        raise _unsupported(part, "blob modality")
    if isinstance(part, OtelUriPart) and part.modality == "image":
        if part.uri is None:
            raise _unsupported(part, "image uri without uri")
        return ImageUrlPart(url=part.uri, media_type=part.mime_type)
    raise _unsupported(part, "user content part type")


def _require_message_parts(
    message: OtelInputMessage | OtelOutputMessage,
) -> tuple[OtelMessagePart, ...]:
    if message.parts is None:
        raise _unsupported(message, "message without parts")
    return message.parts


def _require_message_metadata(message: OtelInputMessage | OtelOutputMessage) -> None:
    if message.name is not None:
        raise _unsupported(message, "message name")
    _require_no_additional_properties(message)


def _require_no_additional_properties(value: OtelStructuredModel) -> None:
    if value.additional_properties:
        raise _unsupported(value, "additional properties")


def _attribute_conversion_error(
    attribute_name: str, description: str
) -> OtelToLangchaintConversionError:
    return OtelToLangchaintConversionError(f"{attribute_name} {description}")


def _unsupported(value: OtelStructuredModel, description: str) -> OtelToLangchaintConversionError:
    return OtelToLangchaintConversionError(
        f"{type(value).__name__} has no langchaint representation for {description}"
    )


__all__ = [
    "OtelBlobPart",
    "OtelChatSpan",
    "OtelCompactionPart",
    "OtelExecuteToolSpan",
    "OtelFilePart",
    "OtelFunctionTool",
    "OtelGenericObject",
    "OtelGenericTool",
    "OtelInputMessage",
    "OtelMessagePart",
    "OtelOtherObject",
    "OtelOutputMessage",
    "OtelReasoningPart",
    "OtelServerToolCallPart",
    "OtelServerToolCallResponsePart",
    "OtelSystemInstructionPart",
    "OtelTextPart",
    "OtelToLangchaintConversionError",
    "OtelToolCallPart",
    "OtelToolCallResponsePart",
    "OtelToolCallResult",
    "OtelToolDefinition",
    "OtelTranscriptionPart",
    "OtelUriPart",
    "generation_input_from_otel",
    "llm_from_otel",
    "output_messages_from_otel",
    "parse_otel_chat",
    "parse_otel_execute_tool",
    "system_prompt_from_otel",
    "tool_schemas_from_otel",
]
