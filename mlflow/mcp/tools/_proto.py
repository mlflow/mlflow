from google.protobuf.descriptor import Descriptor, FieldDescriptor


def _value_schema(field: FieldDescriptor) -> dict[str, object]:
    if field.message_type is not None:
        return response_schema(field.message_type)
    if field.enum_type is not None:
        return {"type": "string", "enum": [v.name for v in field.enum_type.values]}
    match field.cpp_type:
        case FieldDescriptor.CPPTYPE_STRING:  # Includes base64-encoded bytes.
            return {"type": "string"}
        case FieldDescriptor.CPPTYPE_BOOL:
            return {"type": "boolean"}
        case (
            FieldDescriptor.CPPTYPE_INT32
            | FieldDescriptor.CPPTYPE_UINT32
            | FieldDescriptor.CPPTYPE_INT64
            | FieldDescriptor.CPPTYPE_UINT64
        ):
            return {"type": "integer"}
        case FieldDescriptor.CPPTYPE_FLOAT | FieldDescriptor.CPPTYPE_DOUBLE:
            # ProtoJSON spells non-finite floating-point values as strings.
            return {"anyOf": [{"type": "number"}, {"enum": ["NaN", "Infinity", "-Infinity"]}]}
        case _:
            raise ValueError(f"Unsupported MCP response field: {field.full_name}")


def response_schema(message: Descriptor) -> dict[str, object]:
    """Describe the ordinary protobuf messages used by the run and experiment REST tools."""
    if message.GetOptions().map_entry or message.full_name.startswith("google.protobuf."):
        raise ValueError(f"Unsupported MCP response message: {message.full_name}")

    properties = {}
    for field in message.fields:
        if field.message_type is not None and field.message_type.GetOptions().map_entry:
            properties[field.name] = {
                "type": "object",
                "additionalProperties": _value_schema(field.message_type.fields_by_name["value"]),
            }
            continue
        schema = _value_schema(field)
        # Older protobuf releases expose only label; newer ones have removed it.
        repeated = (
            field.is_repeated
            if hasattr(field, "is_repeated")
            else field.label == FieldDescriptor.LABEL_REPEATED
        )
        properties[field.name] = {"type": "array", "items": schema} if repeated else schema
    return {"type": "object", "properties": properties}
