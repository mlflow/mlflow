from google.protobuf.descriptor import Descriptor, FieldDescriptor


def response_schema(message: Descriptor) -> dict[str, object]:
    """Describe the ordinary protobuf messages used by the run and experiment REST tools."""
    if message.GetOptions().map_entry or message.full_name.startswith("google.protobuf."):
        raise ValueError(f"Unsupported MCP response message: {message.full_name}")

    properties = {}
    for field in message.fields:
        if field.message_type is not None:
            schema = response_schema(field.message_type)
        elif field.enum_type is not None:
            schema = {"type": "string", "enum": [v.name for v in field.enum_type.values]}
        elif field.type == FieldDescriptor.TYPE_STRING:
            schema = {"type": "string"}
        elif field.type in (FieldDescriptor.TYPE_INT32, FieldDescriptor.TYPE_INT64):
            schema = {"type": "integer"}
        elif field.type == FieldDescriptor.TYPE_DOUBLE:
            # ProtoJSON spells non-finite metric values as strings.
            schema = {"anyOf": [{"type": "number"}, {"enum": ["NaN", "Infinity", "-Infinity"]}]}
        else:
            raise ValueError(f"Unsupported MCP response field: {field.full_name}")
        # Older protobuf releases expose only label; newer ones have removed it.
        repeated = (
            field.is_repeated
            if hasattr(field, "is_repeated")
            else field.label == FieldDescriptor.LABEL_REPEATED
        )
        properties[field.name] = {"type": "array", "items": schema} if repeated else schema
    return {"type": "object", "properties": properties}
