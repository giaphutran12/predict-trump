from __future__ import annotations

import heapq
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

_TOKEN = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z]+)?")
_STOPWORDS = {
    "a",
    "about",
    "and",
    "are",
    "as",
    "at",
    "be",
    "but",
    "by",
    "date",
    "do",
    "event",
    "for",
    "from",
    "he",
    "i",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "prior",
    "reporter",
    "that",
    "the",
    "this",
    "to",
    "trump",
    "was",
    "we",
    "what",
    "will",
    "with",
    "words",
    "you",
}


def _tokens(text: str) -> list[str]:
    return [token.lower().replace("’", "'") for token in _TOKEN.findall(text)]


def _timestamp(value: str) -> float:
    normalized = value.replace("Z", "+00:00")
    parsed = datetime.fromisoformat(normalized)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.timestamp()


@dataclass(frozen=True)
class RetrievalDocument:
    document_id: str
    source: str
    source_url: str | None
    published_at: str
    text: str
    display_text: str


class TemporalBM25Index:
    def __init__(self, documents: list[RetrievalDocument]) -> None:
        self.documents = documents
        self.timestamps = [_timestamp(document.published_at) for document in documents]
        self.lengths: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for index, document in enumerate(documents):
            counts = Counter(_tokens(document.text))
            self.lengths.append(sum(counts.values()))
            for token, frequency in counts.items():
                self.postings[token].append((index, frequency))
        self.average_length = sum(self.lengths) / len(self.lengths) if self.lengths else 1.0

    def search(
        self,
        query: str,
        *,
        cutoff: str,
        top_k: int = 6,
        lookback_days: int = 730,
        max_per_source_url: int = 2,
    ) -> list[tuple[float, RetrievalDocument]]:
        if top_k <= 0 or lookback_days <= 0 or max_per_source_url <= 0:
            raise ValueError("top_k, lookback_days, and max_per_source_url must be positive")
        cutoff_timestamp = _timestamp(cutoff)
        earliest = cutoff_timestamp - lookback_days * 86400
        scores: dict[int, float] = defaultdict(float)
        query_counts = Counter(
            token for token in _tokens(query) if token not in _STOPWORDS and len(token) > 1
        )
        document_count = len(self.documents)
        k1 = 1.2
        b = 0.75
        max_postings = max(50, int(document_count * 0.05))
        query_terms: list[tuple[float, str, int, list[tuple[int, int]]]] = []
        for token, query_frequency in query_counts.items():
            postings = self.postings.get(token) or []
            if not postings or len(postings) > max_postings:
                continue
            inverse_document_frequency = math.log(
                1 + (document_count - len(postings) + 0.5) / (len(postings) + 0.5)
            )
            query_terms.append(
                (inverse_document_frequency * query_frequency, token, query_frequency, postings)
            )
        query_terms.sort(reverse=True)
        for _, token, query_frequency, postings in query_terms[:32]:
            inverse_document_frequency = math.log(
                1 + (document_count - len(postings) + 0.5) / (len(postings) + 0.5)
            )
            for index, term_frequency in postings:
                published = self.timestamps[index]
                if not earliest <= published < cutoff_timestamp:
                    continue
                length_normalization = k1 * (
                    1 - b + b * self.lengths[index] / self.average_length
                )
                score = inverse_document_frequency * (
                    term_frequency * (k1 + 1) / (term_frequency + length_normalization)
                )
                scores[index] += query_frequency * score
        ranked = heapq.nlargest(
            top_k * 10, scores.items(), key=lambda item: (item[1], -item[0])
        )
        selected: list[tuple[float, RetrievalDocument]] = []
        source_counts: Counter[str] = Counter()
        for index, score in ranked:
            document = self.documents[index]
            source_key = document.source_url or document.document_id
            if source_counts[source_key] >= max_per_source_url:
                continue
            selected.append((score, document))
            source_counts[source_key] += 1
            if len(selected) == top_k:
                break
        return selected


def retrieval_documents(
    train_records: list[dict[str, Any]],
    train_manifest: list[dict[str, Any]],
    truth_posts: list[dict[str, Any]],
) -> list[RetrievalDocument]:
    if len(train_records) != len(train_manifest):
        raise ValueError("training records and manifest must have equal length")
    documents: list[RetrievalDocument] = []
    for index, (record, manifest) in enumerate(
        zip(train_records, train_manifest, strict=True)
    ):
        messages = record.get("messages") or []
        if len(messages) < 3 or not manifest.get("date"):
            continue
        prompt = str(messages[1].get("content") or "")
        answer = str(messages[2].get("content") or "")
        documents.append(
            RetrievalDocument(
                document_id=f"dialogue:{index}",
                source=str(manifest.get("source") or "historical_dialogue"),
                source_url=manifest.get("source_url"),
                published_at=str(manifest["date"]),
                text=f"{prompt}\n{answer}",
                display_text=answer,
            )
        )
    for post in truth_posts:
        content = str(post.get("content") or "").strip()
        published_at = str(post.get("published_at") or post.get("created_at") or "")
        if not content or not published_at:
            continue
        documents.append(
            RetrievalDocument(
                document_id=f"truth:{post.get('id')}",
                source="truth_social",
                source_url=post.get("url"),
                published_at=published_at,
                text=content,
                display_text=content,
            )
        )
    return documents


def augment_records_with_retrieval(
    eval_records: list[dict[str, Any]],
    eval_manifest: list[dict[str, Any]],
    index: TemporalBM25Index,
    *,
    top_k: int = 6,
    lookback_days: int = 730,
    max_context_words: int = 120,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if len(eval_records) != len(eval_manifest):
        raise ValueError("evaluation records and manifest must have equal length")
    augmented: list[dict[str, Any]] = []
    retrieved_counts: Counter[str] = Counter()
    for record, manifest in zip(eval_records, eval_manifest, strict=True):
        messages = [dict(message) for message in record.get("messages") or []]
        if len(messages) < 3 or not manifest.get("date"):
            raise ValueError("each evaluation record needs three messages and a manifest date")
        original_prompt = str(messages[1].get("content") or "")
        cutoff = f"{manifest['date']}T00:00:00+00:00"
        retrieved = index.search(
            original_prompt,
            cutoff=cutoff,
            top_k=top_k,
            lookback_days=lookback_days,
        )
        context = []
        for score, document in retrieved:
            retrieved_counts[document.source] += 1
            context.append(
                {
                    "published_at": document.published_at,
                    "source": document.source,
                    "source_url": document.source_url,
                    "bm25_score": round(score, 6),
                    "text": " ".join(document.display_text.split()[:max_context_words]),
                }
            )
        try:
            situation = json.loads(original_prompt)
        except json.JSONDecodeError:
            situation = {"situation": original_prompt}
        if not isinstance(situation, dict):
            situation = {"situation": situation}
        situation["retrieved_context_before_cutoff"] = context
        messages[1]["content"] = json.dumps(situation, ensure_ascii=False, sort_keys=True)
        augmented.append({**record, "messages": messages})
    return augmented, {
        "examples": len(augmented),
        "top_k": top_k,
        "lookback_days": lookback_days,
        "max_context_words": max_context_words,
        "indexed_documents": len(index.documents),
        "retrieved_by_source": dict(sorted(retrieved_counts.items())),
    }
