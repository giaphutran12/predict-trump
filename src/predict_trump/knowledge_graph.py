from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from statistics import fmean
from typing import Any

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from .temporal_retrieval import RetrievalDocument, TemporalBM25Index, _timestamp

EXTRACTION_VERSION = "temporal-relationship-graph-v1"

_WORD = re.compile(
    r"(?:[^\W_]|[0-9])+(?:[.'’\-](?:[^\W_]|[0-9])+)*", re.UNICODE
)
_PROPER_PHRASE = re.compile(
    r"\b(?:[A-ZÀ-ÖØ-Þ]{2,}|[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ.'’\-]+)"
    r"(?:\s+(?:[A-ZÀ-ÖØ-Þ]{2,}|[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ.'’\-]+)){0,5}\b"
)
_CANDIDATE_STOPWORDS = {
    "A",
    "An",
    "And",
    "Are",
    "As",
    "At",
    "But",
    "Did",
    "Do",
    "Does",
    "For",
    "From",
    "Good",
    "How",
    "I",
    "If",
    "In",
    "Is",
    "It",
    "Mr",
    "No",
    "Now",
    "Of",
    "Okay",
    "On",
    "Or",
    "President",
    "Question",
    "Reporter",
    "So",
    "Thank",
    "That",
    "The",
    "Then",
    "There",
    "They",
    "This",
    "To",
    "Very",
    "Was",
    "We",
    "Well",
    "What",
    "When",
    "Where",
    "Who",
    "Why",
    "Will",
    "Would",
    "Yes",
    "You",
}
_BOILERPLATE_ENTITIES = {
    "donald trump",
    "exchange with reporters",
    "mr president",
    "president",
    "president donald trump",
    "president trump",
    "remarks",
    "remarks prior",
    "reporter",
    "reporters",
    "the president",
    "trump",
}
_SINGLE_ENTITY_ALLOWLIST = {
    "afghanistan",
    "america",
    "canada",
    "china",
    "cuba",
    "europe",
    "france",
    "germany",
    "greenland",
    "india",
    "iran",
    "iraq",
    "israel",
    "japan",
    "mexico",
    "nato",
    "pakistan",
    "russia",
    "syria",
    "taiwan",
    "ukraine",
    "venezuela",
}
_GENERIC_EVENT_TOKENS = {
    "aboard",
    "briefing",
    "departure",
    "en",
    "exchange",
    "gaggle",
    "gaggles",
    "interview",
    "meeting",
    "members",
    "press",
    "prior",
    "remarks",
    "reporter",
    "reporters",
    "signing",
}
_HONORIFIC_STARTS = {
    "chancellor",
    "governor",
    "king",
    "minister",
    "mr",
    "mrs",
    "president",
    "prime",
    "secretary",
    "senator",
    "vice",
}
_ORGANIZATION_HINTS = {
    "administration",
    "agency",
    "army",
    "association",
    "bank",
    "cabinet",
    "committee",
    "congress",
    "court",
    "department",
    "fbi",
    "government",
    "house",
    "nato",
    "party",
    "senate",
    "university",
}
_KNOWN_ALIAS_GROUPS = {
    "benjamin netanyahu": {"netanyahu", "prime minister netanyahu"},
    "elon musk": {"musk"},
    "james d j d vance": {"jd vance", "j d vance", "vice president vance"},
    "joseph r biden jr": {"joe biden", "joseph biden", "president biden"},
    "kamala d harris": {"kamala harris", "harris"},
    "narendra modi": {"modi", "prime minister modi"},
    "vladimir v putin": {"putin", "president putin", "vladimir putin"},
    "volodymyr zelenskyy": {"volodymyr zelensky", "zelensky", "zelenskyy"},
    "xi jinping": {"president xi", "xi"},
}
_SAFE_PERSON_SURNAMES = {
    "biden",
    "carney",
    "erdogan",
    "harris",
    "macron",
    "modi",
    "musk",
    "netanyahu",
    "obama",
    "putin",
    "rubio",
    "starmer",
    "vance",
    "zelensky",
    "zelenskyy",
}


def _normalize(value: str) -> str:
    return " ".join(token.lower().replace("’", "'") for token in _WORD.findall(value))


def _stable_id(kind: str, label: str) -> str:
    digest = hashlib.sha256(f"{kind}:{_normalize(label)}".encode()).hexdigest()[:16]
    return f"{kind}:{digest}"


def _clean_govinfo_name(value: str) -> str:
    parts = [part.strip(" .,;") for part in value.split(",") if part.strip(" .,;")]
    if len(parts) < 2:
        return value.strip(" .,;")
    surname = parts[0]
    given = " ".join(parts[1:])
    return f"{given} {surname}".strip()


def _candidate_phrases(text: str) -> list[str]:
    candidates: list[str] = []
    for match in _PROPER_PHRASE.finditer(text):
        value = " ".join(match.group(0).split()).strip(" .,'\"")
        tokens = value.split()
        if not value or all(token in _CANDIDATE_STOPWORDS for token in tokens):
            continue
        if len(tokens) == 1 and tokens[0] in _CANDIDATE_STOPWORDS:
            continue
        candidates.append(value)
    return candidates


def _kind_for_label(label: str, *, known_person: bool = False) -> str:
    if known_person:
        return "person"
    tokens = set(_normalize(label).split())
    if tokens & _ORGANIZATION_HINTS:
        return "organization"
    return "entity"


@dataclass(frozen=True)
class EntityNode:
    node_id: str
    kind: str
    label: str
    aliases: tuple[str, ...]
    identity_source: str


@dataclass(frozen=True)
class RelationshipDocument:
    document_id: str
    published_at: str
    event: str
    reporter: str
    trump_response: str
    source: str
    source_url: str | None
    prompt_entity_ids: tuple[str, ...]
    response_entity_ids: tuple[str, ...]

    @property
    def entity_ids(self) -> set[str]:
        return set(self.prompt_entity_ids) | set(self.response_entity_ids)


@dataclass(frozen=True)
class GraphSearchResult:
    score: float
    document: RelationshipDocument
    direct_entity_ids: tuple[str, ...]
    bridge_entity_ids: tuple[str, ...]


class EntityRegistry:
    def __init__(self, nodes: list[EntityNode]) -> None:
        self.nodes = {node.node_id: node for node in nodes}
        alias_owners: dict[str, set[str]] = defaultdict(set)
        for node in nodes:
            for alias in node.aliases:
                normalized = _normalize(alias)
                if normalized:
                    alias_owners[normalized].add(node.node_id)
        self.aliases = {
            alias: next(iter(owners))
            for alias, owners in alias_owners.items()
            if len(owners) == 1
        }
        self.alias_lengths = sorted(
            {len(alias.split()) for alias in self.aliases}, reverse=True
        )

    @classmethod
    def build(
        cls,
        train_records: list[dict[str, Any]],
        transcripts: list[dict[str, Any]],
    ) -> EntityRegistry:
        known_people: dict[str, str] = {}
        metadata_candidates: Counter[str] = Counter()
        text_candidates: Counter[str] = Counter()
        for transcript in transcripts:
            for raw_name in transcript.get("names") or []:
                label = _clean_govinfo_name(str(raw_name))
                normalized = _normalize(label)
                if normalized and normalized not in _BOILERPLATE_ENTITIES:
                    known_people.setdefault(normalized, label)
            metadata_text = " ".join(
                [
                    str(transcript.get("title") or ""),
                    *map(str, transcript.get("subjects") or []),
                    *map(str, transcript.get("topics") or []),
                ]
            )
            metadata_candidates.update(
                _normalize(value) for value in _candidate_phrases(metadata_text)
            )
        for record in train_records:
            messages = record.get("messages") or []
            text = "\n".join(str(message.get("content") or "") for message in messages[1:3])
            text_candidates.update(_normalize(value) for value in _candidate_phrases(text))

        labels: dict[str, tuple[str, str]] = {
            normalized: (label, "person") for normalized, label in known_people.items()
        }
        candidates = metadata_candidates | text_candidates
        for normalized in sorted(candidates):
            if not normalized or normalized in labels:
                continue
            tokens = normalized.split()
            token_count = len(tokens)
            content_tokens = [
                token
                for token in tokens
                if token not in ENGLISH_STOP_WORDS and token not in _GENERIC_EVENT_TOKENS
            ]
            if (
                normalized in _BOILERPLATE_ENTITIES
                or all(token in ENGLISH_STOP_WORDS for token in tokens)
                or any(len(token) == 1 for token in tokens)
                or any("'" in token for token in tokens)
                or "trump" in tokens
                or tokens[0] in _HONORIFIC_STARTS
            ):
                continue
            if token_count == 1 and normalized not in _SINGLE_ENTITY_ALLOWLIST:
                continue
            if token_count > 1 and len(content_tokens) < 2:
                continue
            metadata_count = metadata_candidates[normalized]
            text_count = text_candidates[normalized]
            minimum_text_count = 50 if token_count == 1 else 10
            if metadata_count < 2 and text_count < minimum_text_count:
                continue
            label = " ".join(token.capitalize() for token in normalized.split())
            labels[normalized] = (label, _kind_for_label(label))

        person_surnames: dict[str, set[str]] = defaultdict(set)
        for normalized, (_, kind) in labels.items():
            if kind == "person":
                person_surnames[normalized.split()[-1]].add(normalized)

        nodes: list[EntityNode] = []
        for normalized, (label, kind) in sorted(labels.items()):
            aliases = {label, normalized}
            if kind == "person":
                tokens = normalized.split()
                surname = tokens[-1]
                if surname in _SAFE_PERSON_SURNAMES and len(person_surnames[surname]) == 1:
                    aliases.add(surname)
                if len(tokens) >= 2:
                    aliases.add(f"{tokens[0]} {tokens[-1]}")
            for canonical, extras in _KNOWN_ALIAS_GROUPS.items():
                canonical_tokens = canonical.split()
                normalized_tokens = normalized.split()
                same_identity_shape = (
                    canonical == normalized
                    or set(canonical_tokens) == set(normalized_tokens)
                    or (
                        canonical_tokens[0] == normalized_tokens[0]
                        and canonical_tokens[-1] == normalized_tokens[-1]
                    )
                )
                if same_identity_shape:
                    aliases.update(extras)
            nodes.append(
                EntityNode(
                    node_id=_stable_id(kind, normalized),
                    kind=kind,
                    label=label,
                    aliases=tuple(sorted(aliases, key=lambda value: (_normalize(value), value))),
                    identity_source=(
                        "govinfo_document_names" if normalized in known_people else "corpus_surface_form"
                    ),
                )
            )
        return cls(nodes)

    def match(self, text: str) -> set[str]:
        tokens = _normalize(text).split()
        matched: set[str] = set()
        for length in self.alias_lengths:
            if length > len(tokens):
                continue
            for start in range(len(tokens) - length + 1):
                alias = " ".join(tokens[start : start + length])
                node_id = self.aliases.get(alias)
                if node_id:
                    matched.add(node_id)
        return matched

    def labels(self, node_ids: set[str] | tuple[str, ...]) -> list[str]:
        return sorted(self.nodes[node_id].label for node_id in node_ids if node_id in self.nodes)


class TemporalRelationshipGraph:
    def __init__(
        self,
        registry: EntityRegistry,
        documents: list[RelationshipDocument],
    ) -> None:
        self.registry = registry
        self.documents = documents
        self.document_by_id = {document.document_id: document for document in documents}
        self.timestamps = {
            document.document_id: _timestamp(document.published_at) for document in documents
        }
        self.entity_documents: dict[str, set[str]] = defaultdict(set)
        for document in documents:
            for node_id in document.entity_ids:
                self.entity_documents[node_id].add(document.document_id)

    @classmethod
    def build(
        cls,
        train_records: list[dict[str, Any]],
        train_manifest: list[dict[str, Any]],
        transcripts: list[dict[str, Any]],
    ) -> TemporalRelationshipGraph:
        if len(train_records) != len(train_manifest):
            raise ValueError("training records and manifest must have equal length")
        registry = EntityRegistry.build(train_records, transcripts)
        documents: list[RelationshipDocument] = []
        for index, (record, manifest) in enumerate(
            zip(train_records, train_manifest, strict=True)
        ):
            messages = record.get("messages") or []
            published_at = str(manifest.get("date") or "")
            if len(messages) < 3 or not published_at:
                continue
            raw_prompt = str(messages[1].get("content") or "")
            try:
                situation = json.loads(raw_prompt)
            except json.JSONDecodeError:
                situation = {"reporter": raw_prompt}
            if not isinstance(situation, dict):
                situation = {"reporter": str(situation)}
            event = str(situation.get("event") or manifest.get("event") or "")
            reporter = str(situation.get("reporter") or raw_prompt)
            prior_words = str(situation.get("prior_trump_words") or "")
            response = str(messages[2].get("content") or "")
            prompt_entities = registry.match(f"{event}\n{prior_words}\n{reporter}")
            response_entities = registry.match(response)
            documents.append(
                RelationshipDocument(
                    document_id=f"dialogue:{index}",
                    published_at=published_at,
                    event=event,
                    reporter=reporter,
                    trump_response=response,
                    source=str(manifest.get("source") or "historical_dialogue"),
                    source_url=manifest.get("source_url"),
                    prompt_entity_ids=tuple(sorted(prompt_entities)),
                    response_entity_ids=tuple(sorted(response_entities)),
                )
            )
        return cls(registry, documents)

    def _eligible_document_ids(self, cutoff: str, lookback_days: int) -> set[str]:
        cutoff_timestamp = _timestamp(cutoff)
        earliest = cutoff_timestamp - lookback_days * 86400
        return {
            document_id
            for document_id, published in self.timestamps.items()
            if earliest <= published < cutoff_timestamp
        }

    def search(
        self,
        query: str,
        *,
        cutoff: str,
        top_k: int = 20,
        lookback_days: int = 3650,
        lexical_index: TemporalBM25Index | None = None,
        lexical_results: list[tuple[float, RetrievalDocument]] | None = None,
        max_per_source_url: int = 2,
    ) -> list[GraphSearchResult]:
        if top_k <= 0 or lookback_days <= 0 or max_per_source_url <= 0:
            raise ValueError("top_k, lookback_days, and max_per_source_url must be positive")
        query_entities = self.registry.match(query)
        eligible = self._eligible_document_ids(cutoff, lookback_days)
        direct_documents: set[str] = set()
        for node_id in query_entities:
            direct_documents.update(self.entity_documents.get(node_id, set()) & eligible)
        bridge_entities: Counter[str] = Counter()
        for document_id in direct_documents:
            document = self.document_by_id[document_id]
            for node_id in document.entity_ids - query_entities:
                bridge_entities[node_id] += 1
        candidate_ids = set(direct_documents)
        for node_id, _ in bridge_entities.most_common(64):
            candidate_ids.update(self.entity_documents.get(node_id, set()) & eligible)

        lexical_scores: dict[str, float] = {}
        if lexical_results is None and lexical_index is not None:
            lexical_results = lexical_index.search(
                query,
                cutoff=cutoff,
                top_k=max(top_k * 5, 50),
                lookback_days=lookback_days,
                max_per_source_url=10,
            )
        if lexical_results is not None:
            for rank, (_, document) in enumerate(lexical_results, start=1):
                if document.document_id in self.document_by_id:
                    lexical_scores[document.document_id] = 12 / (60 + rank)
                    candidate_ids.add(document.document_id)

        eligible_count = max(len(eligible), 1)
        relevant_entity_ids = set(query_entities) | set(bridge_entities)
        eligible_frequencies = {
            node_id: max(len(self.entity_documents[node_id] & eligible), 1)
            for node_id in relevant_entity_ids
        }
        cutoff_timestamp = _timestamp(cutoff)
        scored: list[GraphSearchResult] = []
        for document_id in candidate_ids:
            if document_id not in eligible:
                continue
            document = self.document_by_id[document_id]
            direct = document.entity_ids & query_entities
            bridges = document.entity_ids & set(bridge_entities)
            graph_score = 0.0
            for node_id in direct:
                frequency = eligible_frequencies[node_id]
                graph_score += math.log1p(eligible_count / frequency)
            for node_id in bridges - direct:
                frequency = eligible_frequencies[node_id]
                graph_score += (
                    0.2
                    * min(bridge_entities[node_id], 5)
                    * math.log1p(eligible_count / frequency)
                )
            age_days = max(
                0.0, (cutoff_timestamp - self.timestamps[document_id]) / 86400
            )
            recency = 1 / (1 + age_days / 3650)
            score = graph_score * recency + lexical_scores.get(document_id, 0.0)
            if score <= 0:
                continue
            scored.append(
                GraphSearchResult(
                    score=score,
                    document=document,
                    direct_entity_ids=tuple(sorted(direct)),
                    bridge_entity_ids=tuple(sorted(bridges - direct)),
                )
            )
        scored.sort(
            key=lambda row: (
                row.score,
                self.timestamps[row.document.document_id],
                row.document.document_id,
            ),
            reverse=True,
        )
        selected: list[GraphSearchResult] = []
        source_counts: Counter[str] = Counter()
        for row in scored:
            source_key = row.document.source_url or row.document.document_id
            if source_counts[source_key] >= max_per_source_url:
                continue
            selected.append(row)
            source_counts[source_key] += 1
            if len(selected) == top_k:
                break
        return selected

    def node_rows(self) -> list[dict[str, Any]]:
        entity_rows = [
            {"node_type": "entity", **asdict(node)}
            for node in sorted(self.registry.nodes.values(), key=lambda row: row.node_id)
        ]
        document_rows = [
            {
                "node_type": "evidence_document",
                "node_id": document.document_id,
                "published_at": document.published_at,
                "event": document.event,
                "source": document.source,
                "source_url": document.source_url,
            }
            for document in self.documents
        ]
        return [*entity_rows, *document_rows]

    def edge_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for document in self.documents:
            for relation, node_ids in (
                ("asked_about", document.prompt_entity_ids),
                ("responded_with_entity", document.response_entity_ids),
            ):
                for node_id in node_ids:
                    rows.append(
                        {
                            "source_node_id": document.document_id,
                            "relation": relation,
                            "target_node_id": node_id,
                            "occurred_at": document.published_at,
                            "published_at": document.published_at,
                            "source_url": document.source_url,
                            "confidence": 1.0,
                            "extraction_version": EXTRACTION_VERSION,
                        }
                    )
        return rows


def _recall(targets: set[str], retrieved: set[str]) -> float | None:
    if not targets:
        return None
    return len(targets & retrieved) / len(targets)


def _summary(values: list[float], hits: int, targets: int) -> dict[str, Any]:
    return {
        "eligible_examples": len(values),
        "target_entities": targets,
        "retrieved_entities": hits,
        "macro_recall": fmean(values) if values else None,
        "micro_recall": hits / targets if targets else None,
    }


def graph_retrieval_ablation(
    eval_records: list[dict[str, Any]],
    eval_manifest: list[dict[str, Any]],
    graph: TemporalRelationshipGraph,
    lexical_index: TemporalBM25Index,
    *,
    top_k: int = 20,
    lookback_days: int = 3650,
) -> dict[str, Any]:
    if len(eval_records) != len(eval_manifest):
        raise ValueError("evaluation records and manifest must have equal length")
    values: dict[str, list[float]] = defaultdict(list)
    hits: Counter[str] = Counter()
    targets: Counter[str] = Counter()
    examples: list[dict[str, Any]] = []
    for index, (record, manifest) in enumerate(
        zip(eval_records, eval_manifest, strict=True)
    ):
        messages = record.get("messages") or []
        if len(messages) < 3 or not manifest.get("date"):
            continue
        prompt = str(messages[1].get("content") or "")
        reference = str(messages[2].get("content") or "")
        cutoff = f"{manifest['date']}T00:00:00+00:00"
        query_entities = graph.registry.match(prompt)
        reference_entities = graph.registry.match(reference)
        novel_targets = reference_entities - query_entities
        lexical_candidates = lexical_index.search(
            prompt,
            cutoff=cutoff,
            top_k=max(top_k * 5, 50),
            lookback_days=lookback_days,
        )
        bm25_results = lexical_candidates[:top_k]
        graph_results = graph.search(
            prompt,
            cutoff=cutoff,
            top_k=top_k,
            lookback_days=lookback_days,
            lexical_results=lexical_candidates,
        )
        graph_entities = {
            node_id for row in graph_results for node_id in row.document.entity_ids
        }
        bm25_entities = {
            node_id
            for _, document in bm25_results
            for node_id in (
                graph.document_by_id.get(document.document_id).entity_ids
                if document.document_id in graph.document_by_id
                else set()
            )
        }
        row: dict[str, Any] = {
            "eval_index": index,
            "cutoff": cutoff,
            "query_entities": graph.registry.labels(query_entities),
            "reference_entities": graph.registry.labels(reference_entities),
            "novel_reference_entities": graph.registry.labels(novel_targets),
        }
        for target_name, target_ids in (
            ("all", reference_entities),
            ("novel", novel_targets),
        ):
            for method, retrieved in (("graph", graph_entities), ("bm25", bm25_entities)):
                value = _recall(target_ids, retrieved)
                row[f"{method}_{target_name}_entity_recall"] = value
                if value is not None:
                    key = f"{method}_{target_name}"
                    values[key].append(value)
                    targets[key] += len(target_ids)
                    hits[key] += len(target_ids & retrieved)
        examples.append(row)

    metrics = {
        key: _summary(values[key], hits[key], targets[key])
        for key in ("graph_all", "bm25_all", "graph_novel", "bm25_novel")
    }
    graph_novel = metrics["graph_novel"]["macro_recall"]
    bm25_novel = metrics["bm25_novel"]["macro_recall"]
    novel_lift = (
        graph_novel - bm25_novel
        if graph_novel is not None and bm25_novel is not None
        else None
    )
    eligible = metrics["graph_novel"]["eligible_examples"]
    return {
        "examples": len(eval_records),
        "top_k": top_k,
        "lookback_days": lookback_days,
        "metrics": metrics,
        "novel_entity_macro_recall_lift_vs_bm25": novel_lift,
        "graph_gate": {
            "minimum_eligible_examples": 20,
            "minimum_novel_entity_macro_recall_lift": 0.05,
            "passed": bool(eligible >= 20 and novel_lift is not None and novel_lift >= 0.05),
        },
        "per_example": examples,
    }


def augment_records_with_graph(
    eval_records: list[dict[str, Any]],
    eval_manifest: list[dict[str, Any]],
    graph: TemporalRelationshipGraph,
    lexical_index: TemporalBM25Index,
    *,
    top_k: int = 6,
    lookback_days: int = 3650,
    max_response_words: int = 80,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if len(eval_records) != len(eval_manifest):
        raise ValueError("evaluation records and manifest must have equal length")
    augmented: list[dict[str, Any]] = []
    evidence_rows = 0
    for record, manifest in zip(eval_records, eval_manifest, strict=True):
        messages = [dict(message) for message in record.get("messages") or []]
        if len(messages) < 3 or not manifest.get("date"):
            raise ValueError("each evaluation record needs three messages and a manifest date")
        raw_prompt = str(messages[1].get("content") or "")
        cutoff = f"{manifest['date']}T00:00:00+00:00"
        results = graph.search(
            raw_prompt,
            cutoff=cutoff,
            top_k=top_k,
            lookback_days=lookback_days,
            lexical_index=lexical_index,
        )
        try:
            situation = json.loads(raw_prompt)
        except json.JSONDecodeError:
            situation = {"situation": raw_prompt}
        if not isinstance(situation, dict):
            situation = {"situation": situation}
        query_entities = graph.registry.match(raw_prompt)
        evidence = []
        for result in results:
            document = result.document
            evidence.append(
                {
                    "published_at": document.published_at,
                    "event": document.event,
                    "source": document.source,
                    "source_url": document.source_url,
                    "matched_entities": graph.registry.labels(
                        set(result.direct_entity_ids)
                    ),
                    "one_hop_entities": graph.registry.labels(
                        set(result.bridge_entity_ids)
                    ),
                    "reporter": document.reporter,
                    "trump_response": " ".join(
                        document.trump_response.split()[:max_response_words]
                    ),
                }
            )
        evidence_rows += len(evidence)
        situation["relationship_memory_before_cutoff"] = {
            "query_entities": graph.registry.labels(query_entities),
            "evidence": evidence,
            "contract": "Every edge is sourced and strictly earlier than this example cutoff.",
        }
        messages[1]["content"] = json.dumps(situation, ensure_ascii=False, sort_keys=True)
        augmented.append({**record, "messages": messages})
    return augmented, {
        "examples": len(augmented),
        "evidence_rows": evidence_rows,
        "top_k": top_k,
        "lookback_days": lookback_days,
        "max_response_words": max_response_words,
        "extraction_version": EXTRACTION_VERSION,
    }


def graph_receipt(graph: TemporalRelationshipGraph) -> dict[str, Any]:
    edge_count = sum(
        len(document.prompt_entity_ids) + len(document.response_entity_ids)
        for document in graph.documents
    )
    return {
        "entities": len(graph.registry.nodes),
        "evidence_documents": len(graph.documents),
        "edges": edge_count,
        "entity_kinds": dict(
            sorted(Counter(node.kind for node in graph.registry.nodes.values()).items())
        ),
        "extraction_version": EXTRACTION_VERSION,
        "generated_at": datetime.now(UTC).isoformat(),
        "relationship_semantics": ["asked_about", "responded_with_entity"],
        "non_claim": "Co-occurrence does not assert friendship, influence, or private knowledge.",
    }


def _evenly_spaced(values: list[int], count: int) -> list[int]:
    if count <= 0 or not values:
        return []
    if count >= len(values):
        return values
    if count == 1:
        return [values[len(values) // 2]]
    return [
        values[round(index * (len(values) - 1) / (count - 1))]
        for index in range(count)
    ]


def build_graph_conditioned_training_set(
    train_records: list[dict[str, Any]],
    train_manifest: list[dict[str, Any]],
    graph: TemporalRelationshipGraph,
    *,
    max_augmented_examples: int = 4_000,
    top_k: int = 3,
    lookback_days: int = 3650,
    max_response_words: int = 40,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    if len(train_records) != len(train_manifest):
        raise ValueError("training records and manifest must have equal length")
    if max_augmented_examples <= 0:
        raise ValueError("max_augmented_examples must be positive")

    novel_candidates: list[int] = []
    entity_candidates: list[int] = []
    entity_sets: dict[int, tuple[set[str], set[str]]] = {}
    for index, record in enumerate(train_records):
        messages = record.get("messages") or []
        if len(messages) < 3 or not train_manifest[index].get("date"):
            continue
        prompt_entities = graph.registry.match(str(messages[1].get("content") or ""))
        response_entities = graph.registry.match(str(messages[2].get("content") or ""))
        if not prompt_entities:
            continue
        entity_sets[index] = (prompt_entities, response_entities)
        entity_candidates.append(index)
        if response_entities - prompt_entities:
            novel_candidates.append(index)

    novel_quota = min(len(novel_candidates), max_augmented_examples // 2)
    selected = _evenly_spaced(novel_candidates, novel_quota)
    selected_set = set(selected)
    remaining_candidates = [
        index for index in entity_candidates if index not in selected_set
    ]
    selected.extend(
        _evenly_spaced(
            remaining_candidates,
            min(max_augmented_examples - len(selected), len(remaining_candidates)),
        )
    )
    selected.sort()

    augmented_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    evidence_rows = 0
    skipped_without_prior_evidence = 0
    for index in selected:
        record = train_records[index]
        manifest = train_manifest[index]
        messages = [dict(message) for message in record.get("messages") or []]
        raw_prompt = str(messages[1].get("content") or "")
        cutoff = f"{manifest['date']}T00:00:00+00:00"
        results = graph.search(
            raw_prompt,
            cutoff=cutoff,
            top_k=top_k,
            lookback_days=lookback_days,
        )
        if not results:
            skipped_without_prior_evidence += 1
            continue
        try:
            situation = json.loads(raw_prompt)
        except json.JSONDecodeError:
            situation = {"situation": raw_prompt}
        if not isinstance(situation, dict):
            situation = {"situation": situation}
        query_entities, response_entities = entity_sets[index]
        evidence = []
        for result in results:
            document = result.document
            evidence.append(
                {
                    "published_at": document.published_at,
                    "event": document.event,
                    "source": document.source,
                    "source_url": document.source_url,
                    "matched_entities": graph.registry.labels(
                        set(result.direct_entity_ids)
                    ),
                    "one_hop_entities": graph.registry.labels(
                        set(result.bridge_entity_ids)
                    ),
                    "reporter": document.reporter,
                    "trump_response": " ".join(
                        document.trump_response.split()[:max_response_words]
                    ),
                }
            )
        evidence_rows += len(evidence)
        situation["relationship_memory_before_cutoff"] = {
            "query_entities": graph.registry.labels(query_entities),
            "evidence": evidence,
            "contract": "Every edge is sourced and strictly earlier than this example cutoff.",
        }
        messages[1]["content"] = json.dumps(situation, ensure_ascii=False, sort_keys=True)
        augmented_pairs.append(
            (
                {**record, "messages": messages},
                {
                    **manifest,
                    "graph_conditioned": True,
                    "source_record_index": index,
                    "novel_response_entities": graph.registry.labels(
                        response_entities - query_entities
                    ),
                },
            )
        )

    combined_pairs = list(zip(train_records, train_manifest, strict=True)) + augmented_pairs
    combined_pairs.sort(
        key=lambda pair: hashlib.sha256(
            json.dumps(pair[0], ensure_ascii=False, sort_keys=True).encode()
        ).hexdigest()
    )
    records = [record for record, _ in combined_pairs]
    manifest = [row for _, row in combined_pairs]
    dates = [str(row.get("date")) for row in manifest if row.get("date")]
    return records, manifest, {
        "original_examples": len(train_records),
        "entity_candidates": len(entity_candidates),
        "novel_entity_candidates": len(novel_candidates),
        "selected_candidates": len(selected),
        "graph_conditioned_examples": len(augmented_pairs),
        "skipped_without_prior_evidence": skipped_without_prior_evidence,
        "output_examples": len(records),
        "evidence_rows": evidence_rows,
        "top_k": top_k,
        "lookback_days": lookback_days,
        "max_response_words": max_response_words,
        "date_start": min(dates) if dates else None,
        "date_end": max(dates) if dates else None,
        "extraction_version": EXTRACTION_VERSION,
        "mixing": "deterministic_hash_interleave_original_plus_graph_conditioned",
    }
