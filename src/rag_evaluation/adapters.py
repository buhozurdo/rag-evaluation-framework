"""Turn the output of an existing RAG pipeline into a ``RAGResponse``.

The adapter reads fields by name (duck typing), so it works with LangGraph states,
``ai-rag-common-framework`` responses, LangChain documents and plain dictionaries
without importing any of them.
"""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from typing import Any

from rag_evaluation.models import DatasetCase, RAGResponse

Selector = str | Callable[[Any], Any]
"""A field name, a dotted path such as ``"result.answer"``, or a function."""

_ANSWER_FIELDS = ("answer", "generation", "response", "output")
_DOCUMENT_FIELDS = (
    "documents",
    "sources",
    "source_documents",
    "retrieved_docs",
    "docs",
    "contexts",
    "context",
)
_DOC_ID_FIELDS = ("retrieved_doc_ids", "doc_ids")
_TEXT_FIELDS = ("page_content", "content", "text")
_METADATA_ID_FIELDS = ("doc_id", "parent_id")
_FALLBACK_METADATA_ID_FIELDS = ("id", "source")

_MISSING: Any = object()


def _get(value: Any, field: str) -> Any:
    if isinstance(value, Mapping):
        return value.get(field, _MISSING)
    return getattr(value, field, _MISSING)


def _first(value: Any, fields: Iterable[str]) -> Any:
    for field in fields:
        found = _get(value, field)
        if found is not _MISSING:
            return found
    return _MISSING


def _field_names(value: Any) -> str:
    names = value.keys() if isinstance(value, Mapping) else getattr(value, "__dict__", {}).keys()
    return ", ".join(sorted(str(name) for name in names)) or "none"


def _select(value: Any, selector: Selector, what: str) -> Any:
    if callable(selector):
        return selector(value)
    current = value
    for part in selector.split("."):
        current = _get(current, part)
        if current is _MISSING:
            raise ValueError(
                f"Cannot read {what} from '{selector}'. Available fields: {_field_names(value)}."
            )
    return current


def _message_text(content: Any) -> str:
    """Return the text of an answer, a chat message, or a list of content blocks."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence):
        blocks = (block if isinstance(block, str) else _get(block, "text") for block in content)
        return "".join(block for block in blocks if isinstance(block, str))
    nested = _get(content, "content")
    if nested is _MISSING:
        raise ValueError(
            f"The answer must be text or a chat message, got {type(content).__name__}."
        )
    return _message_text(nested)


def _last_assistant_message(state: Any) -> Any:
    messages = _get(state, "messages")
    if messages is _MISSING or not isinstance(messages, Sequence):
        return _MISSING
    for message in reversed(messages):
        if _first(message, ("type", "role")) in ("ai", "assistant"):
            return message
    return _MISSING


def _unwrap_document(item: Any) -> Any:
    """Strip the score from ``(document, score)`` pairs and search results."""
    if isinstance(item, tuple) and item:
        item = item[0]
    nested = _get(item, "document")
    return item if nested is _MISSING or isinstance(nested, str) else nested


class StateAdapter:
    """Reads the answer and the retrieved documents from a pipeline's output.

    Every argument is a field name, a dotted path or a function. When one is left out,
    the adapter looks for common names: ``answer``, ``generation``, ``response`` or
    ``output`` (then the last assistant message in ``messages``) for the answer, and
    ``documents``, ``sources``, ``source_documents``, ``retrieved_docs``, ``docs``,
    ``contexts`` or ``context`` for the documents.

    ``doc_id`` is read from each document, first as a metadata key and then as a field.
    It has to produce the ids used in ``DatasetCase.expected_doc_ids``. By default the
    adapter tries the metadata keys ``doc_id`` and ``parent_id``, the document's own
    ``id``, and the metadata keys ``id`` and ``source``. Vector stores often assign
    random ids to chunks, so set ``doc_id`` explicitly when that is the case.

    ``doc_ids`` points to a ready-made list of ids in the output and replaces ``doc_id``.

    Missing data raises ``ValueError`` instead of being scored as zero.
    """

    def __init__(
        self,
        *,
        answer: Selector | None = None,
        documents: Selector | None = None,
        doc_id: Selector | None = None,
        doc_ids: Selector | None = None,
    ) -> None:
        if doc_id is not None and doc_ids is not None:
            raise ValueError("Pass doc_id or doc_ids, not both.")
        self._answer = answer
        self._documents = documents
        self._doc_id = doc_id
        self._doc_ids = doc_ids

    def to_response(
        self, case_id: str, state: Any, *, latency_ms: float | None = None
    ) -> RAGResponse:
        """Build the ``RAGResponse`` of one case from a pipeline's output."""
        documents = [_unwrap_document(item) for item in self._read_documents(state)]
        return RAGResponse(
            case_id=case_id,
            answer=self._read_answer(state),
            contexts=[self._read_text(document) for document in documents],
            retrieved_doc_ids=self._read_doc_ids(state, documents),
            latency_ms=latency_ms,
        )

    def wrap(self, invoke: Callable[[DatasetCase], Any]) -> Callable[[DatasetCase], RAGResponse]:
        """Make a pipeline for ``Evaluator.evaluate`` that also records latency."""

        def pipeline(case: DatasetCase) -> RAGResponse:
            start = time.perf_counter()
            state = invoke(case)
            elapsed = (time.perf_counter() - start) * 1000
            return self.to_response(case.id, state, latency_ms=elapsed)

        return pipeline

    def awrap(
        self, invoke: Callable[[DatasetCase], Awaitable[Any]]
    ) -> Callable[[DatasetCase], Awaitable[RAGResponse]]:
        """Make a pipeline for ``Evaluator.aevaluate`` that also records latency."""

        async def pipeline(case: DatasetCase) -> RAGResponse:
            start = time.perf_counter()
            state = await invoke(case)
            elapsed = (time.perf_counter() - start) * 1000
            return self.to_response(case.id, state, latency_ms=elapsed)

        return pipeline

    def _read_answer(self, state: Any) -> str:
        if self._answer is not None:
            return _message_text(_select(state, self._answer, "the answer"))
        found = _first(state, _ANSWER_FIELDS)
        if found is _MISSING:
            found = _last_assistant_message(state)
        if found is _MISSING:
            raise ValueError(
                "No answer found. Pass answer= with the field to read. "
                f"Available fields: {_field_names(state)}."
            )
        return _message_text(found)

    def _read_documents(self, state: Any) -> list[Any]:
        if self._documents is not None:
            found = _select(state, self._documents, "the documents")
        else:
            found = _first(state, _DOCUMENT_FIELDS)
            if found is _MISSING:
                raise ValueError(
                    "No retrieved documents found. Pass documents= with the field to read. "
                    f"Available fields: {_field_names(state)}."
                )
        if found is None:
            return []
        if isinstance(found, str):
            return [found]
        if isinstance(found, Mapping) or not isinstance(found, Iterable):
            raise ValueError(f"The documents must be a list, got {type(found).__name__}.")
        return list(found)

    def _read_doc_ids(self, state: Any, documents: list[Any]) -> list[str]:
        if self._doc_ids is not None:
            return [str(item) for item in _select(state, self._doc_ids, "the document ids")]
        if self._doc_id is None:
            listed = _first(state, _DOC_ID_FIELDS)
            if listed is not _MISSING and listed is not None:
                return [str(item) for item in listed]
        # Plain strings are contexts with no identity, so they only feed the judge metrics.
        return [self._read_doc_id(doc) for doc in documents if not isinstance(doc, str)]

    def _read_doc_id(self, document: Any) -> str:
        metadata = _get(document, "metadata")
        if callable(self._doc_id):
            found = self._doc_id(document)
        elif self._doc_id is not None:
            found = _get(metadata, self._doc_id)
            if found is _MISSING:
                found = _select(document, self._doc_id, "the document id")
        else:
            candidates = (
                *(_get(metadata, field) for field in _METADATA_ID_FIELDS),
                _get(document, "id"),
                *(_get(metadata, field) for field in _FALLBACK_METADATA_ID_FIELDS),
            )
            found = next((c for c in candidates if c is not _MISSING and c is not None), None)
        if found is None or found == "":
            raise ValueError(
                "A retrieved document has no id. Pass doc_id= with the metadata key or "
                "field that holds it."
            )
        return str(found)

    @staticmethod
    def _read_text(document: Any) -> str:
        if isinstance(document, str):
            return document
        text = _first(document, _TEXT_FIELDS)
        if not isinstance(text, str):
            raise ValueError(
                "A retrieved document has no text in 'page_content', 'content' or 'text'. "
                f"Available fields: {_field_names(document)}."
            )
        return text
