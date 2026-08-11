from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from .io import write_jsonl

DIALOGUE_SYSTEM_PROMPT = (
    "Predict Donald Trump's immediate response to the reporter in this specific situation. "
    "Output only what Trump says next."
)


def dominant_speaker_id(words: list[dict[str, Any]]) -> str:
    counts = Counter(
        str(word["speaker_id"])
        for word in words
        if word.get("type") == "word" and word.get("speaker_id") is not None
    )
    if not counts:
        raise ValueError("transcript has no diarized words")
    return counts.most_common(1)[0][0]


def elevenlabs_turns(
    transcript: dict[str, Any], *, trump_speaker_id: str | None = None
) -> list[dict[str, Any]]:
    words = [word for word in transcript.get("words") or [] if isinstance(word, dict)]
    trump_id = trump_speaker_id or dominant_speaker_id(words)
    turns: list[dict[str, Any]] = []
    for word in words:
        speaker_id = word.get("speaker_id")
        text = str(word.get("text") or "")
        if speaker_id is None or not text:
            continue
        speaker = "trump" if str(speaker_id) == trump_id else "reporter"
        start = float(word.get("start") or 0)
        end = float(word.get("end") or start)
        if not turns or turns[-1]["speaker_id"] != str(speaker_id):
            turns.append(
                {
                    "speaker": speaker,
                    "speaker_id": str(speaker_id),
                    "start": start,
                    "end": end,
                    "text": text,
                }
            )
        else:
            turns[-1]["text"] += text
            turns[-1]["end"] = end
    for turn in turns:
        turn["text"] = " ".join(str(turn["text"]).split())
    return [turn for turn in turns if turn["text"]]


def question_answer_pairs(turns: list[dict[str, Any]]) -> list[dict[str, str]]:
    pairs: list[dict[str, str]] = []
    reporter_context: list[str] = []
    for turn in turns:
        speaker = turn.get("speaker")
        text = str(turn.get("text") or "").strip()
        if not text:
            continue
        if speaker == "reporter":
            reporter_context.append(text)
            continue
        if speaker != "trump":
            reporter_context = []
            continue
        if reporter_context:
            pairs.append({"question": " ".join(reporter_context), "answer": text})
            reporter_context = []
    return pairs


def dialogue_examples(
    transcript: dict[str, Any], *, max_answer_words: int = 160, prior_trump_words: int = 80
) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    reporter_context: list[str] = []
    prior_trump = ""
    for turn in transcript.get("turns") or []:
        if not isinstance(turn, dict):
            continue
        speaker = turn.get("speaker")
        text = str(turn.get("text") or "").strip()
        if not text:
            continue
        if speaker == "reporter":
            reporter_context.append(text)
            continue
        if speaker != "trump":
            reporter_context = []
            continue
        if reporter_context:
            answer_words = text.split()
            examples.append(
                {
                    "source_url": transcript.get("source_url"),
                    "source": transcript.get("source"),
                    "date": transcript.get("date"),
                    "event": transcript.get("title"),
                    "prior_trump_words": " ".join(prior_trump.split()[-prior_trump_words:]),
                    "reporter": " ".join(reporter_context),
                    "answer": " ".join(answer_words[:max_answer_words]),
                }
            )
            reporter_context = []
        prior_trump = text
    return examples


def _dialogue_training_record(example: dict[str, Any]) -> dict[str, Any]:
    situation = {
        "date": example.get("date"),
        "event": example.get("event"),
        "prior_trump_words": example.get("prior_trump_words"),
        "reporter": example.get("reporter"),
    }
    return {
        "messages": [
            {"role": "system", "content": DIALOGUE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": json.dumps(situation, ensure_ascii=False, sort_keys=True),
            },
            {"role": "assistant", "content": example["answer"]},
        ]
    }


def _dialogue_manifest_record(example: dict[str, Any]) -> dict[str, Any]:
    return {
        "source_url": example.get("source_url"),
        "source": example.get("source"),
        "date": example.get("date"),
        "event": example.get("event"),
    }


def _example_fingerprint(example: dict[str, Any]) -> str:
    normalized = re.sub(
        r"\s+",
        " ",
        f"{example.get('reporter', '')}\n{example.get('answer', '')}".lower(),
    ).strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _deduplicate_examples(
    examples: list[dict[str, Any]], *, excluded_fingerprints: set[str] | None = None
) -> tuple[list[dict[str, Any]], int, set[str]]:
    seen = set(excluded_fingerprints or set())
    unique: list[dict[str, Any]] = []
    duplicate_count = 0
    for example in examples:
        fingerprint = _example_fingerprint(example)
        if fingerprint in seen:
            duplicate_count += 1
            continue
        seen.add(fingerprint)
        unique.append(example)
    return unique, duplicate_count, seen


def export_dialogue_sft(
    corpus: list[dict[str, Any]],
    *,
    output_directory: Path,
    train_fraction: float = 0.9,
    max_answer_words: int = 160,
) -> dict[str, Any]:
    transcripts = [
        transcript
        for transcript in corpus
        if transcript.get("date") and transcript.get("turns")
    ]
    transcripts.sort(key=lambda row: (str(row["date"]), str(row.get("source_url") or "")))
    if len(transcripts) < 2:
        raise ValueError("at least two dated dialogue transcripts are required")
    buckets = sorted({str(row.get("chronology_bucket") or str(row["date"])[:7]) for row in transcripts})
    if len(buckets) < 2:
        raise ValueError("at least two chronology buckets are required")
    bucket_split = max(1, min(len(buckets) - 1, int(len(buckets) * train_fraction)))
    train_buckets = set(buckets[:bucket_split])
    train_transcripts = [
        row
        for row in transcripts
        if str(row.get("chronology_bucket") or str(row["date"])[:7]) in train_buckets
    ]
    eval_transcripts = [row for row in transcripts if row not in train_transcripts]
    train_examples = [
        example
        for transcript in train_transcripts
        for example in dialogue_examples(transcript, max_answer_words=max_answer_words)
    ]
    eval_examples = [
        example
        for transcript in eval_transcripts
        for example in dialogue_examples(transcript, max_answer_words=max_answer_words)
    ]
    output_directory.mkdir(parents=True, exist_ok=True)
    counts = {
        "train": write_jsonl(
            output_directory / "dialogue-train.jsonl",
            map(_dialogue_training_record, train_examples),
        ),
        "eval": write_jsonl(
            output_directory / "dialogue-eval.jsonl",
            map(_dialogue_training_record, eval_examples),
        ),
        "train_manifest": write_jsonl(
            output_directory / "dialogue-train.manifest.jsonl",
            map(_dialogue_manifest_record, train_examples),
        ),
        "eval_manifest": write_jsonl(
            output_directory / "dialogue-eval.manifest.jsonl",
            map(_dialogue_manifest_record, eval_examples),
        ),
    }
    return {
        "counts": counts,
        "train_transcripts": len(train_transcripts),
        "eval_transcripts": len(eval_transcripts),
        "cutoff_date": eval_transcripts[0]["date"],
        "cutoff_bucket": str(
            eval_transcripts[0].get("chronology_bucket") or str(eval_transcripts[0]["date"])[:7]
        ),
        "max_answer_words": max_answer_words,
    }


def export_current_holdout_sft(
    archive_corpus: list[dict[str, Any]],
    current_corpus: list[dict[str, Any]],
    *,
    additional_train_corpus: list[dict[str, Any]] | None = None,
    output_directory: Path,
    current_train_fraction: float = 0.75,
    max_answer_words: int = 160,
) -> dict[str, Any]:
    """Train on history plus early current events and evaluate only on later current events."""
    archive = [row for row in archive_corpus if row.get("date") and row.get("turns")]
    current = [row for row in current_corpus if row.get("date") and row.get("turns")]
    archive.sort(key=lambda row: (str(row["date"]), str(row.get("source_url") or "")))
    current.sort(key=lambda row: (str(row["date"]), str(row.get("source_url") or "")))
    buckets = sorted({str(row["date"])[:7] for row in current})
    if len(buckets) < 2:
        raise ValueError("at least two current-era chronology buckets are required")
    bucket_split = max(1, min(len(buckets) - 1, int(len(buckets) * current_train_fraction)))
    train_buckets = set(buckets[:bucket_split])
    current_train = [row for row in current if str(row["date"])[:7] in train_buckets]
    current_eval = [row for row in current if str(row["date"])[:7] not in train_buckets]
    cutoff_date = str(current_eval[0]["date"])
    if archive and str(archive[-1]["date"]) >= cutoff_date:
        raise ValueError("archive corpus must end before the current-era evaluation cutoff")

    additional = [
        row
        for row in (additional_train_corpus or [])
        if row.get("date") and row.get("turns")
    ]
    additional.sort(key=lambda row: (str(row["date"]), str(row.get("source_url") or "")))
    additional_train = [row for row in additional if str(row["date"]) < cutoff_date]
    additional_excluded = [row for row in additional if str(row["date"]) >= cutoff_date]

    train_examples_raw = [
        example
        for transcript in [*archive, *current_train, *additional_train]
        for example in dialogue_examples(transcript, max_answer_words=max_answer_words)
    ]
    eval_examples_raw = [
        example
        for transcript in current_eval
        for example in dialogue_examples(transcript, max_answer_words=max_answer_words)
    ]
    train_examples, train_duplicates, train_fingerprints = _deduplicate_examples(
        train_examples_raw
    )
    eval_examples, eval_duplicates, eval_fingerprints = _deduplicate_examples(
        eval_examples_raw, excluded_fingerprints=train_fingerprints
    )
    auxiliary_eval_examples_raw = [
        example
        for transcript in additional_excluded
        for example in dialogue_examples(transcript, max_answer_words=max_answer_words)
    ]
    auxiliary_eval_examples, auxiliary_eval_duplicates, _ = _deduplicate_examples(
        auxiliary_eval_examples_raw, excluded_fingerprints=eval_fingerprints
    )
    if not train_examples or not eval_examples:
        raise ValueError("both training and current-era evaluation examples are required")

    output_directory.mkdir(parents=True, exist_ok=True)
    counts = {
        "train": write_jsonl(
            output_directory / "final-dialogue-train.jsonl",
            map(_dialogue_training_record, train_examples),
        ),
        "eval": write_jsonl(
            output_directory / "final-dialogue-eval.jsonl",
            map(_dialogue_training_record, eval_examples),
        ),
        "train_manifest": write_jsonl(
            output_directory / "final-dialogue-train.manifest.jsonl",
            map(_dialogue_manifest_record, train_examples),
        ),
        "eval_manifest": write_jsonl(
            output_directory / "final-dialogue-eval.manifest.jsonl",
            map(_dialogue_manifest_record, eval_examples),
        ),
        "auxiliary_eval": write_jsonl(
            output_directory / "final-dialogue-auxiliary-eval.jsonl",
            map(_dialogue_training_record, auxiliary_eval_examples),
        ),
        "auxiliary_eval_manifest": write_jsonl(
            output_directory / "final-dialogue-auxiliary-eval.manifest.jsonl",
            map(_dialogue_manifest_record, auxiliary_eval_examples),
        ),
    }
    return {
        "counts": counts,
        "archive_train_transcripts": len(archive),
        "current_train_transcripts": len(current_train),
        "additional_train_transcripts": len(additional_train),
        "additional_transcripts_excluded_at_or_after_cutoff": len(additional_excluded),
        "auxiliary_eval_transcripts": len(additional_excluded),
        "auxiliary_eval_date_start": (
            str(additional_excluded[0]["date"]) if additional_excluded else None
        ),
        "auxiliary_eval_date_end": (
            str(additional_excluded[-1]["date"]) if additional_excluded else None
        ),
        "current_eval_transcripts": len(current_eval),
        "cutoff_date": cutoff_date,
        "cutoff_bucket": str(current_eval[0]["date"])[:7],
        "duplicates_removed": {
            "train": train_duplicates,
            "eval_or_train_eval_overlap": eval_duplicates,
            "auxiliary_eval_or_prior_overlap": auxiliary_eval_duplicates,
        },
        "max_answer_words": max_answer_words,
    }
