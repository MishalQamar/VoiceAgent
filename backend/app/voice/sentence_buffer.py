import re


_SENTENCE_PATTERN = re.compile(
    r"^(.+?[.!?]+)(?:\s+|$)",
    re.DOTALL,
)


class SentenceBuffer:
    def __init__(self) -> None:
        self._text = ""

    def add(
        self,
        delta: str,
    ) -> list[str]:
        self._text += delta

        completed_sentences: list[str] = []

        while True:
            match = _SENTENCE_PATTERN.match(
                self._text
            )

            if match is None:
                break

            sentence = match.group(1).strip()

            self._text = self._text[
                match.end():
            ]

            if sentence:
                completed_sentences.append(
                    sentence
                )

        return completed_sentences

    def flush(self) -> str | None:
        remaining_text = self._text.strip()
        self._text = ""

        return remaining_text or None

    def clear(self) -> None:
        self._text = ""
