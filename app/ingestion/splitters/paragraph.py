def split_into_paragraphs(text: str) -> list[str]:
    chunks: list[str] = []

    for part in text.split("\n\n"):
        chunk = part.strip()
        if chunk:
            chunks.append(chunk)

    return chunks
