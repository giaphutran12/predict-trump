from __future__ import annotations

import hashlib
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
    document_type: str = "statement"
    event_time: str | None = None
    content_sha256: str | None = None
    reveals_outcome: bool = False
    public_available_at: str | None = None
    project_ingested_at: str | None = None
    valid_from: str | None = None
    valid_to: str | None = None
    system_seen_from: str | None = None
    system_seen_to: str | None = None


class TemporalBM25Index:
    def __init__(self, documents: list[RetrievalDocument]) -> None:
        self.documents = documents
        self.timestamps = [_timestamp(document.published_at) for document in documents]
        self.lengths: list[int] = []
        self.term_counts: list[Counter[str]] = []
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for index, document in enumerate(documents):
            counts = Counter(_tokens(document.text))
            self.term_counts.append(counts)
            self.lengths.append(sum(counts.values()))
            for token, frequency in counts.items():
                self.postings[token].append((index, frequency))
        self.average_length = sum(self.lengths) / len(self.lengths) if self.lengths else 1.0
        self._eligible_statistics_cache: dict[str, dict[str, Any]] = {}

    def _eligible_statistics(self, indices: list[int]) -> dict[str, Any]:
        manifest_rows = [
            {
                "document_id": self.documents[index].document_id,
                "content_sha256": self.documents[index].content_sha256,
                "published_at": self.documents[index].published_at,
                "public_available_at": self.documents[index].public_available_at,
                "project_ingested_at": self.documents[index].project_ingested_at,
                "valid_from": self.documents[index].valid_from,
                "valid_to": self.documents[index].valid_to,
                "system_seen_from": self.documents[index].system_seen_from,
                "system_seen_to": self.documents[index].system_seen_to,
            }
            for index in indices
        ]
        manifest_hash = hashlib.sha256(
            json.dumps(manifest_rows, separators=(",", ":"), sort_keys=True).encode("utf-8")
        ).hexdigest()
        cached = self._eligible_statistics_cache.get(manifest_hash)
        if cached is not None:
            return cached
        document_frequencies: Counter[str] = Counter()
        for index in indices:
            document_frequencies.update(self.term_counts[index].keys())
        statistics = {
            "eligible_manifest_hash": manifest_hash,
            "document_count": len(indices),
            "average_length": (
                sum(self.lengths[index] for index in indices) / len(indices) if indices else 1.0
            ),
            "document_frequencies": document_frequencies,
        }
        self._eligible_statistics_cache[manifest_hash] = statistics
        return statistics

    def search(
        self,
        query: str,
        *,
        cutoff: str,
        top_k: int = 6,
        lookback_days: int = 730,
        max_per_source_url: int = 2,
        target: RetrievalTarget | None = None,
        system_time: str | None = None,
    ) -> list[tuple[float, RetrievalDocument]]:
        results, _ = self.search_with_receipt(
            query,
            cutoff=cutoff,
            top_k=top_k,
            lookback_days=lookback_days,
            max_per_source_url=max_per_source_url,
            target=target,
            system_time=system_time,
        )
        return results

    def search_with_receipt(
        self,
        query: str,
        *,
        cutoff: str,
        top_k: int = 6,
        lookback_days: int = 730,
        max_per_source_url: int = 2,
        target: RetrievalTarget | None = None,
        system_time: str | None = None,
    ) -> tuple[list[tuple[float, RetrievalDocument]], dict[str, Any]]:
        if top_k <= 0 or lookback_days <= 0 or max_per_source_url <= 0:
            raise ValueError("top_k, lookback_days, and max_per_source_url must be positive")
        cutoff_timestamp = _timestamp(cutoff)
        system_timestamp = _timestamp(system_time) if system_time else cutoff_timestamp
        earliest = cutoff_timestamp - lookback_days * 86400
        excluded_reasons: Counter[str] = Counter()
        eligible_indices = []
        for index, published in enumerate(self.timestamps):
            document = self.documents[index]
            public_available = (
                _timestamp(document.public_available_at)
                if document.public_available_at
                else published
            )
            ingested = (
                _timestamp(document.project_ingested_at)
                if document.project_ingested_at
                else published
            )
            evidence_v2_cutoff = bool(document.public_available_at or document.project_ingested_at)
            if evidence_v2_cutoff:
                valid_from = (
                    _timestamp(document.valid_from) if document.valid_from else public_available
                )
                valid_to = _timestamp(document.valid_to) if document.valid_to else None
                system_from = (
                    _timestamp(document.system_seen_from) if document.system_seen_from else ingested
                )
                system_to = _timestamp(document.system_seen_to) if document.system_seen_to else None
                time_eligible = (
                    earliest <= published
                    and public_available <= cutoff_timestamp
                    and ingested <= system_timestamp
                    and valid_from <= cutoff_timestamp
                    and (valid_to is None or cutoff_timestamp < valid_to)
                    and system_from <= system_timestamp
                    and (system_to is None or system_timestamp < system_to)
                )
            else:
                time_eligible = earliest <= published < cutoff_timestamp
            if not time_eligible:
                continue
            reason = target_leakage_reason(self.documents[index], target) if target else None
            if reason:
                excluded_reasons[reason] += 1
                continue
            eligible_indices.append(index)
        eligible_set = set(eligible_indices)
        statistics = self._eligible_statistics(eligible_indices)
        scores: dict[int, float] = defaultdict(float)
        query_counts = Counter(
            token for token in _tokens(query) if token not in _STOPWORDS and len(token) > 1
        )
        document_count = int(statistics["document_count"])
        if document_count == 0:
            return [], {
                "eligible_document_count": 0,
                "eligible_manifest_hash": statistics["eligible_manifest_hash"],
                "average_length": statistics["average_length"],
                "valid_cutoff": cutoff,
                "system_cutoff": system_time or cutoff,
                "excluded_by_reason": dict(sorted(excluded_reasons.items())),
                "retrieval_hash": _retrieval_hash([]),
            }
        k1 = 1.2
        b = 0.75
        max_postings = max(50, int(document_count * 0.05))
        query_terms: list[tuple[float, str, int, list[tuple[int, int]]]] = []
        for token, query_frequency in query_counts.items():
            postings = [
                (index, frequency)
                for index, frequency in (self.postings.get(token) or [])
                if index in eligible_set
            ]
            eligible_frequency = int(statistics["document_frequencies"].get(token, 0))
            if not postings or eligible_frequency > max_postings:
                continue
            inverse_document_frequency = math.log(
                1 + (document_count - eligible_frequency + 0.5) / (eligible_frequency + 0.5)
            )
            query_terms.append(
                (inverse_document_frequency * query_frequency, token, query_frequency, postings)
            )
        query_terms.sort(reverse=True)
        for _, token, query_frequency, postings in query_terms[:32]:
            eligible_frequency = int(statistics["document_frequencies"][token])
            inverse_document_frequency = math.log(
                1 + (document_count - eligible_frequency + 0.5) / (eligible_frequency + 0.5)
            )
            for index, term_frequency in postings:
                length_normalization = k1 * (
                    1 - b + b * self.lengths[index] / statistics["average_length"]
                )
                score = inverse_document_frequency * (
                    term_frequency * (k1 + 1) / (term_frequency + length_normalization)
                )
                scores[index] += query_frequency * score
        ranked = heapq.nlargest(top_k * 10, scores.items(), key=lambda item: (item[1], -item[0]))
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
        receipt_rows = [
            {"document_id": document.document_id, "score": round(score, 12)}
            for score, document in selected
        ]
        return selected, {
            "eligible_document_count": document_count,
            "eligible_manifest_hash": statistics["eligible_manifest_hash"],
            "average_length": statistics["average_length"],
            "valid_cutoff": cutoff,
            "system_cutoff": system_time or cutoff,
            "excluded_by_reason": dict(sorted(excluded_reasons.items())),
            "retrieval_hash": _retrieval_hash(receipt_rows),
        }


@dataclass(frozen=True)
class RetrievalTarget:
    condition_id: str
    decision_boundary: str
    resolution_evidence_ids: frozenset[str] = frozenset()
    semantic_outcome_terms: tuple[str, ...] = ()


def target_leakage_reason(
    document: RetrievalDocument, target: RetrievalTarget | None
) -> str | None:
    if target is None:
        return None
    if document.document_id in target.resolution_evidence_ids:
        return "TARGET_RESOLUTION_EVIDENCE"
    boundary = _timestamp(target.decision_boundary)
    event_timestamp = _timestamp(document.event_time or document.published_at)
    if document.document_type == "official_action" and event_timestamp >= boundary:
        return "POST_DECISION_OFFICIAL_ACTION"
    if document.reveals_outcome:
        return "SEMANTIC_OUTCOME_SUMMARY"
    normalized = " ".join(_tokens(document.text))
    if any(" ".join(_tokens(term)) in normalized for term in target.semantic_outcome_terms):
        return "SEMANTIC_OUTCOME_SUMMARY"
    return None


def _retrieval_hash(rows: list[dict[str, Any]]) -> str:
    return hashlib.sha256(
        json.dumps(rows, separators=(",", ":"), sort_keys=True).encode("utf-8")
    ).hexdigest()


def retrieval_documents(
    train_records: list[dict[str, Any]],
    train_manifest: list[dict[str, Any]],
    truth_posts: list[dict[str, Any]],
) -> list[RetrievalDocument]:
    if len(train_records) != len(train_manifest):
        raise ValueError("training records and manifest must have equal length")
    documents: list[RetrievalDocument] = []
    for index, (record, manifest) in enumerate(zip(train_records, train_manifest, strict=True)):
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
