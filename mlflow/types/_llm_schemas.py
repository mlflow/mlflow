from mlflow.types.schema import AnyType, Array, ColSpec, DataType, Map, Object, Property, Schema

# turn off formatting for the model signatures to preserve readability
# fmt: off

_token_usage_stats_col_spec = ColSpec(
    name="usage",
    type=Object(
        [
            Property("prompt_tokens", DataType.long),
            Property("completion_tokens", DataType.long),
            Property("total_tokens", DataType.long),
        ]
    ),
    required=False,
)
_custom_inputs_col_spec = ColSpec(name="custom_inputs", type=Map(AnyType()), required=False)
_custom_outputs_col_spec = ColSpec(name="custom_outputs", type=Map(AnyType()), required=False)

CHAT_MODEL_INPUT_SCHEMA = Schema(
    [
        ColSpec(
            name="messages",
            type=Array(
                Object(
                    [
                        Property("role", DataType.string),
                        Property("content", DataType.string, False),
                        Property("name", DataType.string, False),
                        Property("refusal", DataType.string, False),
                        Property("tool_calls", Array(Object([
                            Property("id", DataType.string),
                            Property("function", Object([
                                Property("name", DataType.string),
                                Property("arguments", DataType.string),
                            ])),
                            Property("type", DataType.string),
                        ])), False),
                        Property("tool_call_id", DataType.string, False),
                    ]
                )
            ),
        ),
        ColSpec(name="temperature", type=DataType.double, required=False),
        ColSpec(name="max_tokens", type=DataType.long, required=False),
        ColSpec(name="stop", type=Array(DataType.string), required=False),
        ColSpec(name="n", type=DataType.long, required=False),
        ColSpec(name="stream", type=DataType.boolean, required=False),
        ColSpec(name="top_p", type=DataType.double, required=False),
        ColSpec(name="top_k", type=DataType.long, required=False),
        ColSpec(name="frequency_penalty", type=DataType.double, required=False),
        ColSpec(name="presence_penalty", type=DataType.double, required=False),
        ColSpec(
            name="tools",
            type=Array(
                Object([
                    Property("type", DataType.string),
                    Property("function", Object([
                        Property("name", DataType.string),
                        Property("description", DataType.string, False),
                        Property("parameters", Object([
                            Property("properties", Map(Object([
                                Property("type", DataType.string),
                                Property("description", DataType.string, False),
                                Property("enum", Array(DataType.string), False),
                                Property("items", Object([Property("type", DataType.string)]), False), # noqa
                            ]))),
                            Property("type", DataType.string, False),
                            Property("required", Array(DataType.string), False),
                            Property("additionalProperties", DataType.boolean, False),
                        ])),
                        Property("strict", DataType.boolean, False),
                    ]), False),
                ]),
            ),
            required=False,
        ),
        _custom_inputs_col_spec,
    ]
)

CHAT_MODEL_OUTPUT_SCHEMA = Schema(
    [
        ColSpec(name="id", type=DataType.string),
        ColSpec(name="object", type=DataType.string),
        ColSpec(name="created", type=DataType.long),
        ColSpec(name="model", type=DataType.string),
        ColSpec(
            name="choices",
            type=Array(Object([
                Property("index", DataType.long),
                Property("message", Object([
                    Property("role", DataType.string),
                    Property("content", DataType.string, False),
                    Property("name", DataType.string, False),
                    Property("refusal", DataType.string, False),
                    Property("tool_calls", Array(Object([
                        Property("id", DataType.string),
                        Property("function", Object([
                            Property("name", DataType.string),
                            Property("arguments", DataType.string),
                        ])),
                        Property("type", DataType.string),
                    ])), False),
                    Property("tool_call_id", DataType.string, False),
                ])),
                Property("finish_reason", DataType.string),
            ])),
        ),
        _token_usage_stats_col_spec,
        _custom_outputs_col_spec
    ]
)

COMPLETIONS_MODEL_INPUT_SCHEMA = Schema(
    [
        ColSpec(name="prompt", type=DataType.string),
        ColSpec(name="temperature", type=DataType.double, required=False),
        ColSpec(name="max_tokens", type=DataType.long, required=False),
        ColSpec(name="stop", type=Array(DataType.string), required=False),
        ColSpec(name="n", type=DataType.long, required=False),
        ColSpec(name="stream", type=DataType.boolean, required=False),
    ]
)

COMPLETIONS_MODEL_OUTPUT_SCHEMA = Schema(
    [
        ColSpec(name="id", type=DataType.string),
        ColSpec(name="object", type=DataType.string),
        ColSpec(name="created", type=DataType.long),
        ColSpec(name="model", type=DataType.string),
        ColSpec(
            name="choices",
            type=Array(
                Object(
                    [
                        Property("index", DataType.long),
                        Property(
                            "text",
                            DataType.string,
                        ),
                        Property("finish_reason", DataType.string),
                    ]
                )
            ),
        ),
        ColSpec(
            name="usage",
            type=Object(
                [
                    Property("prompt_tokens", DataType.long),
                    Property("completion_tokens", DataType.long),
                    Property("total_tokens", DataType.long),
                ]
            ),
        ),
    ]
)

EMBEDDING_MODEL_INPUT_SCHEMA = Schema(
    [
        ColSpec(name="input", type=DataType.string),
    ]
)

EMBEDDING_MODEL_OUTPUT_SCHEMA = Schema(
    [
        ColSpec(name="object", type=DataType.string),
        ColSpec(
            name="data",
            type=Array(
                Object(
                    [
                        Property("index", DataType.long),
                        Property("object", DataType.string),
                        Property("embedding", Array(DataType.double)),
                    ]
                )
            ),
        ),
        ColSpec(
            name="usage",
            type=Object(
                [
                    Property("prompt_tokens", DataType.long),
                    Property("total_tokens", DataType.long),
                ]
            ),
        ),
    ]
)
# fmt: on
