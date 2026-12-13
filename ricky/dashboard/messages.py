from ricky.llm.prompt import message_parts


def parts_json(text: str) -> list[dict[str, object]]:
    return [
        {"kind": part.kind, "text": part.text.strip(), "attributes": dict(part.attributes)}
        for part in message_parts(text)
        if part.text.strip()
    ]
