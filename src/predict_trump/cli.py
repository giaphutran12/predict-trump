from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import __version__
from .action_forecasting import (
    ACTION_BASELINE_HISTORY_WINDOW_EVENTS,
    aggregate_expert_predictions,
    build_action_ontology,
    build_action_slates,
    build_expert_prompt_records,
    evaluate_action_baseline,
    normalize_action_events,
)
from .archive import (
    collect_archive_transcripts,
    discover_archive_transcript_urls,
    enrich_archive_dates,
)
from .context_sensitivity import context_sensitivity_report
from .contracts import OperatorError, UnknownSchemaVersionError, terminal_receipt
from .current_dialogue import build_current_dialogue_corpus, transcribe_gaggles
from .dialogue import export_current_holdout_sft, export_dialogue_sft
from .elevenlabs import transcribe_with_diarization
from .evaluation import evaluate, split_by_event_time
from .fireworks import check_authentication, export_sft
from .fireworks_action import run_action_experts
from .fireworks_deployment import run_tuned_evaluation
from .fireworks_inference import DEFAULT_MODEL, run_fireworks_evaluation
from .fireworks_training import FireworksTrainingClient
from .forward_context import build_forward_context
from .forward_sampling import run_forward_sampling
from .generation_evaluation import (
    combine_evaluation_sets,
    evaluate_generations,
    event_balanced_sample,
    nearest_question_predictions,
    paired_generation_comparison,
)
from .govinfo import collect_govinfo_dialogue, discover_govinfo_packages
from .io import read_jsonl, write_json, write_jsonl
from .knowledge_graph import (
    TemporalRelationshipGraph,
    augment_records_with_graph,
    build_graph_conditioned_training_set,
    graph_receipt,
    graph_retrieval_ablation,
)
from .market_projection import project_next_utterance_mentions
from .paper import rolling_phrase_paper_forecasts
from .paper_evaluation import evaluate_paper_forecasts
from .polymarket import normalize_events, normalize_open_events, search_events
from .prices import enrich_opening_prices
from .temporal_retrieval import (
    TemporalBM25Index,
    augment_records_with_retrieval,
    retrieval_documents,
)
from .transcripts import (
    build_corpus,
    discover_white_house_videos,
    download_captions,
    export_next_utterance_sft,
)
from .truth_social import collect_truth_social_snapshot

DEFAULT_RAW_PATH = Path("data/raw/polymarket-events.jsonl")
DEFAULT_MARKETS_PATH = Path("data/processed/resolved-mention-markets.jsonl")
DEFAULT_PRICED_MARKETS_PATH = Path("data/processed/resolved-mention-markets-priced.jsonl")
DEFAULT_REPORT_PATH = Path("artifacts/baseline-report.json")
DEFAULT_FIREWORKS_DIRECTORY = Path("data/fireworks")
DEFAULT_VIDEO_MANIFEST_PATH = Path("data/raw/whitehouse-trump-videos.jsonl")
DEFAULT_CAPTION_DIRECTORY = Path("data/raw/youtube-captions")
DEFAULT_CORPUS_PATH = Path("data/utterance/whitehouse-trump-corpus.jsonl")
DEFAULT_ARCHIVE_MANIFEST_PATH = Path("data/raw/trump-white-house-archive-manifest.jsonl")
DEFAULT_ARCHIVE_CORPUS_PATH = Path("data/utterance/trump-white-house-archive.jsonl")
DEFAULT_CURRENT_DIALOGUE_PATH = Path("data/utterance/current-white-house-gaggles.jsonl")
DEFAULT_ELEVENLABS_DIRECTORY = Path("data/raw/elevenlabs")
DEFAULT_GOVINFO_MANIFEST_PATH = Path("data/raw/govinfo-current-dialogue-manifest.jsonl")
DEFAULT_GOVINFO_CORPUS_PATH = Path("data/utterance/govinfo-current-dialogue.jsonl")
DEFAULT_TRUTH_SOCIAL_DIRECTORY = Path("data/raw/truth-social")
DEFAULT_TRUTH_SOCIAL_PATH = Path("data/utterance/truth-social-posts.jsonl")
DEFAULT_TRUTH_SOCIAL_RECEIPT = Path("artifacts/truth-social-snapshot-receipt.json")
DEFAULT_ACTIVE_MARKETS_PATH = Path("data/paper/active-mention-markets.jsonl")
DEFAULT_PAPER_BASELINE_PATH = Path("data/paper/phrase-history-forecasts.jsonl")
DEFAULT_PAPER_REPORT_PATH = Path("artifacts/paper-evaluation.json")
DEFAULT_FORWARD_SOURCES_PATH = Path("data/paper/forward-sources.jsonl")
DEFAULT_FORWARD_CONTEXT_PATH = Path("data/paper/forward-context.json")
DEFAULT_ACTION_RAW_PATH = Path("data/raw/polymarket-trump-events.jsonl")
DEFAULT_ACTION_HISTORY_PATH = Path("data/processed/resolved-action-markets.jsonl")
DEFAULT_ACTIVE_ACTION_PATH = Path("data/paper/active-action-markets.jsonl")
DEFAULT_ACTION_ONTOLOGY_PATH = Path("artifacts/action-ontology.json")
DEFAULT_ACTION_BASELINE_PATH = Path("artifacts/action-baseline.json")
DEFAULT_ACTION_SLATES_PATH = Path("data/paper/action-slates.jsonl")
DEFAULT_ACTION_PROMPTS_PATH = Path("data/paper/action-expert-prompts.jsonl")
DEFAULT_ACTION_PREDICTIONS_PATH = Path("data/paper/action-expert-predictions.jsonl")
DEFAULT_ACTION_EXPERT_REPORT_PATH = Path("artifacts/action-expert-run.json")
DEFAULT_ACTION_FORECASTS_PATH = Path("data/paper/action-forecasts.jsonl")

logger = logging.getLogger(__name__)


class _CurrentStderrHandler(logging.StreamHandler):
    def emit(self, record: logging.LogRecord) -> None:
        self.stream = sys.stderr
        super().emit(record)


def _collect(args: argparse.Namespace) -> None:
    events = search_events(args.query, max_pages=args.max_pages)
    markets = normalize_events(events)
    raw_count = write_jsonl(args.raw_output, events)
    market_count = write_jsonl(args.markets_output, markets)
    print(
        json.dumps(
            {
                "events": raw_count,
                "resolved_binary_mention_markets": market_count,
                "raw_output": str(args.raw_output),
                "markets_output": str(args.markets_output),
            },
            indent=2,
        )
    )


def _collect_active(args: argparse.Namespace) -> None:
    events = search_events(args.query, max_pages=args.max_pages)
    observed_at = datetime.now(UTC)
    markets = normalize_open_events(events, observed_at=observed_at)
    count = write_jsonl(args.output, markets)
    print(
        json.dumps(
            {
                "observed_at": observed_at.isoformat(),
                "events": len({row["event_id"] for row in markets}),
                "active_mention_markets": count,
                "output": str(args.output),
                "paper_trading_only": True,
            },
            indent=2,
            sort_keys=True,
        )
    )


def _collect_actions(args: argparse.Namespace) -> None:
    events = search_events(args.query, max_pages=args.max_pages)
    observed_at = datetime.now(UTC)
    resolved, active, receipt = normalize_action_events(events, observed_at=observed_at)
    raw_count = write_jsonl(args.raw_output, events)
    resolved_count = write_jsonl(args.resolved_output, resolved)
    active_count = write_jsonl(args.active_output, active)
    ontology = build_action_ontology([*resolved, *active])
    full_receipt = {
        **receipt,
        "raw_events_written": raw_count,
        "resolved_written": resolved_count,
        "active_written": active_count,
        "raw_output": str(args.raw_output),
        "resolved_output": str(args.resolved_output),
        "active_output": str(args.active_output),
        "ontology": ontology,
    }
    write_json(args.ontology_output, full_receipt)
    logger.info(
        "collected action market corpus resolved=%d active=%d ontology=%s",
        resolved_count,
        active_count,
        args.ontology_output,
    )
    print(json.dumps(full_receipt, indent=2, sort_keys=True))


def _action_baseline(args: argparse.Namespace) -> None:
    rows = list(read_jsonl(args.input))
    report = evaluate_action_baseline(
        rows,
        train_fraction=args.train_fraction,
        prior_strength=args.prior_strength,
        history_window_events=args.history_window_events,
        include_signal_markets=args.include_signal_markets,
    )
    write_json(args.output, report)
    logger.info(
        "wrote action baseline eval_rows=%d gate=%s output=%s",
        report["evaluation_rows"],
        report["promotion_gates"],
        args.output,
    )
    print(json.dumps(report, indent=2, sort_keys=True))


def _relationship_evidence_for_actions(
    active: list[dict[str, Any]],
    context: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, list[dict[str, Any]]]:
    if not active:
        logger.info(
            "relationship graph skipped because no cutoff-safe action markets were selected"
        )
        return {}
    if not args.graph_train.exists() or not args.graph_train_manifest.exists():
        logger.warning(
            "relationship graph skipped because inputs are missing train=%s manifest=%s",
            args.graph_train,
            args.graph_train_manifest,
        )
        return {}
    train = list(read_jsonl(args.graph_train))
    manifest = list(read_jsonl(args.graph_train_manifest))
    transcripts = [
        row for path in args.graph_transcript_input if path.exists() for row in read_jsonl(path)
    ]
    graph = TemporalRelationshipGraph.build(train, manifest, transcripts)
    cutoff = str(context["cutoff"])
    evidence_by_market: dict[str, list[dict[str, Any]]] = {}
    for market in active:
        rows = []
        for result in graph.search(
            str(market["market_question"]),
            cutoff=cutoff,
            top_k=args.graph_top_k,
            lookback_days=args.graph_lookback_days,
        ):
            document = result.document
            rows.append(
                {
                    "published_at": document.published_at,
                    "event": document.event,
                    "source": document.source,
                    "source_url": document.source_url,
                    "matched_entities": graph.registry.labels(set(result.direct_entity_ids)),
                    "one_hop_entities": graph.registry.labels(set(result.bridge_entity_ids)),
                    "reporter": document.reporter,
                    "trump_response": " ".join(document.trump_response.split()[:40]),
                }
            )
        evidence_by_market[str(market["market_id"])] = rows
    logger.info(
        "retrieved action relationship evidence markets=%d rows=%d",
        len(active),
        sum(len(rows) for rows in evidence_by_market.values()),
    )
    return evidence_by_market


def _build_action_slates(args: argparse.Namespace) -> None:
    active = list(read_jsonl(args.active))
    context = json.loads(args.context.read_text(encoding="utf-8"))
    draft_slates = build_action_slates(
        active,
        context,
        max_candidates_per_horizon=args.max_candidates_per_horizon,
        allow_post_cutoff_markets_for_audit=args.allow_post_cutoff_markets_for_audit,
        allow_legacy_api_deadlines_for_audit=args.allow_legacy_api_deadlines_for_audit,
    )
    selected_market_ids = {
        str(candidate["market_id"]) for slate in draft_slates for candidate in slate["candidates"]
    }
    selected_active = [
        market for market in active if str(market["market_id"]) in selected_market_ids
    ]
    relationship_evidence = _relationship_evidence_for_actions(selected_active, context, args)
    slates = build_action_slates(
        active,
        context,
        relationship_evidence=relationship_evidence,
        max_candidates_per_horizon=args.max_candidates_per_horizon,
        allow_post_cutoff_markets_for_audit=args.allow_post_cutoff_markets_for_audit,
        allow_legacy_api_deadlines_for_audit=args.allow_legacy_api_deadlines_for_audit,
    )
    prompts = build_expert_prompt_records(slates, prompt_version=args.prompt_version)
    slate_count = write_jsonl(args.slates_output, slates)
    prompt_count = write_jsonl(args.prompts_output, prompts)
    receipt = {
        "slates": slate_count,
        "candidates": sum(len(row["candidates"]) for row in slates),
        "expert_prompts": prompt_count,
        "prompt_version": args.prompt_version,
        "relationship_evidence_rows": sum(
            len(row["evidence"]["relationship_history"]) for row in slates
        ),
        "slates_output": str(args.slates_output),
        "prompts_output": str(args.prompts_output),
        "paper_trading_only": True,
    }
    logger.info(
        "wrote action slates slates=%d prompts=%d outputs=%s,%s",
        slate_count,
        prompt_count,
        args.slates_output,
        args.prompts_output,
    )
    print(json.dumps(receipt, indent=2, sort_keys=True))


def _run_action_experts(args: argparse.Namespace) -> None:
    report = run_action_experts(
        list(read_jsonl(args.input)),
        predictions_output=args.predictions_output,
        report_output=args.report_output,
        model=args.model,
        max_tokens=args.max_tokens,
        limit=args.limit,
        service_tier=args.service_tier,
        baseline_report_path=args.baseline_report,
    )
    print(json.dumps(report, indent=2, sort_keys=True))


def _aggregate_action_experts(args: argparse.Namespace) -> None:
    reports = aggregate_expert_predictions(
        list(read_jsonl(args.slates)),
        list(read_jsonl(args.prompts)),
        list(read_jsonl(args.predictions)),
        minimum_experts=args.minimum_experts,
        allow_legacy_unhashed_predictions_for_audit=(
            args.allow_legacy_unhashed_predictions_for_audit
        ),
        allow_invalid_inputs_for_audit=args.allow_invalid_inputs_for_audit,
    )
    count = write_jsonl(args.output, reports)
    receipt = {
        "forecasts": count,
        "output": str(args.output),
        "winners": [row["winner"] for row in reports],
        "validated_edge": False,
        "paper_trading_only": True,
        "orders_placed": 0,
    }
    logger.info("wrote action ensemble forecasts=%d output=%s", count, args.output)
    print(json.dumps(receipt, indent=2, sort_keys=True))


def _paper_baseline(args: argparse.Namespace) -> None:
    forecasts = rolling_phrase_paper_forecasts(
        list(read_jsonl(args.history)),
        list(read_jsonl(args.active)),
        prior_strength=args.prior_strength,
    )
    count = write_jsonl(args.output, forecasts)
    print(
        json.dumps(
            {
                "forecasts": count,
                "output": str(args.output),
                "paper_trading_only": True,
                "orders_placed": 0,
            },
            indent=2,
            sort_keys=True,
        )
    )


def _paper_evaluate(args: argparse.Namespace) -> None:
    report = evaluate_paper_forecasts(
        list(read_jsonl(args.forecasts)),
        list(read_jsonl(args.resolved)),
    )
    write_json(args.output, report)
    print(json.dumps(report, indent=2, sort_keys=True))


def _build_forward_context(args: argparse.Namespace) -> None:
    cutoff = datetime.now(UTC) if args.cutoff is None else datetime.fromisoformat(args.cutoff)
    context = build_forward_context(
        list(read_jsonl(args.posts)),
        list(read_jsonl(args.sources)),
        list(read_jsonl(args.active)),
        cutoff=cutoff,
        max_posts=args.max_posts,
    )
    write_json(args.output, context)
    print(
        json.dumps(
            {
                "cutoff": context["cutoff"],
                "recent_posts": len(context["generation_context"]["recent_truth_social_posts"]),
                "current_events": len(context["generation_context"]["current_events"]),
                "market_phrases_withheld": True,
                "output": str(args.output),
            },
            indent=2,
            sort_keys=True,
        )
    )


def _sample_forward(args: argparse.Namespace) -> None:
    context = json.loads(args.context.read_text(encoding="utf-8"))
    report = run_forward_sampling(
        context,
        output_path=args.output,
        model=args.model,
        samples=args.samples,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        service_tier=args.service_tier,
    )
    print(json.dumps(report, indent=2, sort_keys=True))


def _project_forward_mentions(args: argparse.Namespace) -> None:
    samples = [str(row["prediction"]) for row in read_jsonl(args.samples)]
    projections = [
        project_next_utterance_mentions(samples, market) for market in read_jsonl(args.active)
    ]
    count = write_jsonl(args.output, projections)
    print(
        json.dumps(
            {
                "projections": count,
                "samples": len(samples),
                "forecast_horizon": "next_public_utterance_only",
                "market_horizon_not_comparable": True,
                "output": str(args.output),
            },
            indent=2,
            sort_keys=True,
        )
    )


def _context_sensitivity(args: argparse.Namespace) -> None:
    variants = {path.stem: list(read_jsonl(path)) for path in args.projections}
    report = context_sensitivity_report(
        variants,
        max_stable_range=args.max_stable_range,
    )
    write_json(args.output, report)
    print(
        json.dumps(
            {
                "context_variants": report["context_variants"],
                "shared_markets": report["shared_markets"],
                "unstable_markets": report["unstable_markets"],
                "actionable": False,
                "output": str(args.output),
            },
            indent=2,
            sort_keys=True,
        )
    )


def _evaluate(args: argparse.Namespace) -> None:
    rows = list(read_jsonl(args.input))
    report = evaluate(rows, train_fraction=args.train_fraction)
    write_json(args.output, report)
    print(json.dumps(report, indent=2, sort_keys=True))


def _enrich_prices(args: argparse.Namespace) -> None:
    rows = list(read_jsonl(args.input))
    _, evaluation, _ = split_by_event_time(rows, train_fraction=args.train_fraction)
    event_ids = {str(row["event_id"]) for row in evaluation}
    enriched, receipt = enrich_opening_prices(
        rows,
        event_ids=event_ids,
        window_hours=args.window_hours,
        max_workers=args.workers,
    )
    count = write_jsonl(args.output, enriched)
    print(json.dumps({"rows": count, **receipt}, indent=2, sort_keys=True))


def _export_sft(args: argparse.Namespace) -> None:
    rows = list(read_jsonl(args.input))
    receipt = export_sft(rows, args.output_directory, train_fraction=args.train_fraction)
    print(json.dumps(receipt, indent=2, sort_keys=True))


def _auth_check(_: argparse.Namespace) -> None:
    if not check_authentication():
        raise SystemExit("Fireworks authentication failed")
    print("Fireworks authentication: OK")


def _collect_transcripts(args: argparse.Namespace) -> None:
    videos = discover_white_house_videos(min_duration_seconds=args.min_duration)
    manifest_count = write_jsonl(args.video_manifest, videos)
    download_receipt = download_captions(
        videos,
        raw_directory=args.caption_directory,
        max_workers=args.workers,
        limit=args.limit,
    )
    selected = videos[: args.limit] if args.limit else videos
    corpus_receipt = build_corpus(
        selected,
        raw_directory=args.caption_directory,
        output_path=args.corpus_output,
    )
    print(
        json.dumps(
            {
                "discovered_videos": manifest_count,
                "downloads": download_receipt,
                "corpus": corpus_receipt,
            },
            indent=2,
            sort_keys=True,
        )
    )


def _export_utterance_sft(args: argparse.Namespace) -> None:
    corpus = list(read_jsonl(args.input))
    receipt = export_next_utterance_sft(
        corpus,
        output_directory=args.output_directory,
        train_fraction=args.train_fraction,
        context_words=args.context_words,
        target_words=args.target_words,
    )
    print(json.dumps(receipt, indent=2, sort_keys=True))


def _diarize(args: argparse.Namespace) -> None:
    receipt = transcribe_with_diarization(
        args.input,
        args.output,
        duration_seconds=args.duration_seconds,
    )
    print(json.dumps(receipt, indent=2, sort_keys=True))


def _collect_archive(args: argparse.Namespace) -> None:
    manifest = discover_archive_transcript_urls(batch_size=args.sitemap_batch_size)
    manifest_count = write_jsonl(args.manifest_output, manifest)
    receipt = collect_archive_transcripts(
        manifest,
        output_path=args.corpus_output,
        batch_size=args.article_batch_size,
    )
    print(json.dumps({"manifest": manifest_count, **receipt}, indent=2, sort_keys=True))


def _export_dialogue_sft(args: argparse.Namespace) -> None:
    corpus = list(read_jsonl(args.input))
    receipt = export_dialogue_sft(
        corpus,
        output_directory=args.output_directory,
        train_fraction=args.train_fraction,
        max_answer_words=args.max_answer_words,
    )
    print(json.dumps(receipt, indent=2, sort_keys=True))


def _export_current_holdout_sft(args: argparse.Namespace) -> None:
    archive = list(read_jsonl(args.archive_input))
    current = [row for path in args.current_input for row in read_jsonl(path)]
    additional_train = [
        row for path in args.additional_train_input if path.exists() for row in read_jsonl(path)
    ]
    receipt = export_current_holdout_sft(
        archive,
        current,
        additional_train_corpus=additional_train,
        output_directory=args.output_directory,
        current_train_fraction=args.current_train_fraction,
        max_answer_words=args.max_answer_words,
    )
    print(json.dumps(receipt, indent=2, sort_keys=True))


def _enrich_archive_dates(args: argparse.Namespace) -> None:
    corpus = list(read_jsonl(args.input))
    manifest = list(read_jsonl(args.manifest))
    receipt = enrich_archive_dates(corpus, manifest, output_path=args.output)
    print(json.dumps(receipt, indent=2, sort_keys=True))


def _retrieval_baseline(args: argparse.Namespace) -> None:
    train = list(read_jsonl(args.train))
    evaluation = list(read_jsonl(args.eval))
    if args.limit:
        evaluation = evaluation[: args.limit]
    predictions = nearest_question_predictions(train, evaluation)
    count = write_jsonl(args.predictions_output, predictions)
    report = evaluate_generations(predictions)
    write_json(args.report_output, report)
    print(json.dumps({"predictions": count, **report}, indent=2, sort_keys=True))


def _balance_dialogue_eval(args: argparse.Namespace) -> None:
    records, manifest, receipt = event_balanced_sample(
        list(read_jsonl(args.input)),
        list(read_jsonl(args.manifest)),
        limit=args.limit,
    )
    write_jsonl(args.output, records)
    write_jsonl(args.manifest_output, manifest)
    write_json(args.receipt, receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))


def _combine_dialogue_eval(args: argparse.Namespace) -> None:
    if len(args.input) != len(args.manifest):
        raise ValueError("--input and --manifest must have the same number of paths")
    records, manifest, receipt = combine_evaluation_sets(
        [
            (record_path.stem, list(read_jsonl(record_path)), list(read_jsonl(manifest_path)))
            for record_path, manifest_path in zip(args.input, args.manifest, strict=True)
        ]
    )
    write_jsonl(args.output, records)
    write_jsonl(args.manifest_output, manifest)
    write_json(args.receipt, receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))


def _fireworks_evaluate(args: argparse.Namespace) -> None:
    records = list(read_jsonl(args.input))
    report = run_fireworks_evaluation(
        records,
        predictions_output=args.predictions_output,
        report_output=args.report_output,
        model=args.model,
        max_tokens=args.max_tokens,
        limit=args.limit,
        service_tier=args.service_tier,
    )
    print(json.dumps(report, indent=2, sort_keys=True))


def _compare_generations(args: argparse.Namespace) -> None:
    candidate = list(read_jsonl(args.candidate))
    baseline = list(read_jsonl(args.baseline))
    if args.start_index is not None:
        candidate = [row for row in candidate if int(row["eval_index"]) >= args.start_index]
        baseline = [row for row in baseline if int(row["eval_index"]) >= args.start_index]
    if args.end_index_exclusive is not None:
        candidate = [row for row in candidate if int(row["eval_index"]) < args.end_index_exclusive]
        baseline = [row for row in baseline if int(row["eval_index"]) < args.end_index_exclusive]
    groups = None
    if args.manifest:
        groups = {
            index: str(row.get("source_url") or f"{row.get('date', '')}|{row.get('event', '')}")
            for index, row in enumerate(read_jsonl(args.manifest))
        }
    report = paired_generation_comparison(
        candidate,
        baseline,
        groups=groups,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
    )
    write_json(args.output, report)
    print(json.dumps(report, indent=2, sort_keys=True))


def _score_generations(args: argparse.Namespace) -> None:
    rows = list(read_jsonl(args.input))
    if args.start_index is not None:
        rows = [row for row in rows if int(row["eval_index"]) >= args.start_index]
    if args.end_index_exclusive is not None:
        rows = [row for row in rows if int(row["eval_index"]) < args.end_index_exclusive]
    report = evaluate_generations(rows)
    write_json(args.output, report)
    print(json.dumps(report, indent=2, sort_keys=True))


def _fireworks_upload_dataset(args: argparse.Namespace) -> None:
    with FireworksTrainingClient() as client:
        dataset = client.upload_dataset(args.input, prefix=args.prefix)
    safe_receipt = {
        key: dataset.get(key)
        for key in ("name", "displayName", "state", "exampleCount", "estimatedTokenCount")
    }
    print(json.dumps(safe_receipt, indent=2, sort_keys=True))


def _fireworks_train(args: argparse.Namespace) -> None:
    with FireworksTrainingClient() as client:
        job = client.launch_sft(
            dataset=args.dataset,
            evaluation_dataset=args.evaluation_dataset,
            estimated_token_count=args.estimated_token_count,
            output_model_id=args.output_model_id,
            job_id=args.job_id,
            epochs=args.epochs,
            base_model=args.base_model,
        )
    safe_receipt = {
        key: job.get(key)
        for key in (
            "name",
            "displayName",
            "state",
            "dataset",
            "outputModel",
            "baseModel",
            "epochs",
            "estimatedCost",
        )
    }
    print(json.dumps(safe_receipt, indent=2, sort_keys=True))


def _fireworks_job(args: argparse.Namespace) -> None:
    with FireworksTrainingClient() as client:
        receipt = client.reconcile_sft_job(args.job_id)
    print(json.dumps(receipt, indent=2, sort_keys=True))


def _fireworks_evaluate_tuned(args: argparse.Namespace) -> None:
    report = run_tuned_evaluation(
        list(read_jsonl(args.input)),
        model=args.model,
        predictions_output=args.predictions_output,
        report_output=args.report_output,
        limit=args.limit,
        max_tokens=args.max_tokens,
        max_runtime_minutes=args.max_runtime_minutes,
    )
    print(json.dumps(report, indent=2, sort_keys=True))


def _collect_gaggles(args: argparse.Namespace) -> None:
    videos = list(read_jsonl(args.video_manifest))
    transcript_receipt = transcribe_gaggles(
        videos,
        output_directory=args.transcript_directory,
        limit=args.limit,
    )
    corpus_receipt = build_current_dialogue_corpus(
        videos,
        transcript_directory=args.transcript_directory,
        output_path=args.corpus_output,
    )
    print(
        json.dumps(
            {"transcription": transcript_receipt, "corpus": corpus_receipt},
            indent=2,
            sort_keys=True,
        )
    )


def _collect_govinfo(args: argparse.Namespace) -> None:
    packages = discover_govinfo_packages(args.start_date, args.end_date)
    manifest_count = write_jsonl(args.manifest_output, packages)
    receipt = collect_govinfo_dialogue(
        packages,
        output_path=args.corpus_output,
        batch_size=args.batch_size,
    )
    print(json.dumps({"manifest": manifest_count, **receipt}, indent=2, sort_keys=True))


def _collect_truth_social(args: argparse.Namespace) -> None:
    receipt = collect_truth_social_snapshot(
        raw_directory=args.raw_directory,
        output_path=args.output,
        receipt_path=args.receipt,
    )
    print(json.dumps(receipt, indent=2, sort_keys=True))


def _augment_retrieval(args: argparse.Namespace) -> None:
    documents = retrieval_documents(
        list(read_jsonl(args.train)),
        list(read_jsonl(args.train_manifest)),
        list(read_jsonl(args.posts)),
    )
    index = TemporalBM25Index(documents)
    augmented, receipt = augment_records_with_retrieval(
        list(read_jsonl(args.eval)),
        list(read_jsonl(args.eval_manifest)),
        index,
        top_k=args.top_k,
        lookback_days=args.lookback_days,
        max_context_words=args.max_context_words,
    )
    count = write_jsonl(args.output, augmented)
    write_json(args.receipt, receipt)
    print(json.dumps({"output_records": count, **receipt}, indent=2, sort_keys=True))


def _build_relationship_graph(args: argparse.Namespace) -> None:
    train = list(read_jsonl(args.train))
    train_manifest = list(read_jsonl(args.train_manifest))
    transcripts = [
        row for path in args.transcript_input if path.exists() for row in read_jsonl(path)
    ]
    graph = TemporalRelationshipGraph.build(train, train_manifest, transcripts)
    nodes = write_jsonl(args.nodes_output, graph.node_rows())
    edges = write_jsonl(args.edges_output, graph.edge_rows())
    receipt = {
        **graph_receipt(graph),
        "nodes_output": str(args.nodes_output),
        "edges_output": str(args.edges_output),
        "written_nodes": nodes,
        "written_edges": edges,
    }
    write_json(args.receipt, receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))


def _graph_retrieval_ablation(args: argparse.Namespace) -> None:
    train = list(read_jsonl(args.train))
    train_manifest = list(read_jsonl(args.train_manifest))
    evaluation = list(read_jsonl(args.eval))
    evaluation_manifest = list(read_jsonl(args.eval_manifest))
    transcripts = [
        row for path in args.transcript_input if path.exists() for row in read_jsonl(path)
    ]
    graph = TemporalRelationshipGraph.build(train, train_manifest, transcripts)
    lexical_index = TemporalBM25Index(retrieval_documents(train, train_manifest, []))
    report = graph_retrieval_ablation(
        evaluation,
        evaluation_manifest,
        graph,
        lexical_index,
        top_k=args.top_k,
        lookback_days=args.lookback_days,
    )
    if report["graph_gate"]["passed"]:
        augmented, augmentation_receipt = augment_records_with_graph(
            evaluation,
            evaluation_manifest,
            graph,
            lexical_index,
            top_k=args.context_top_k,
            lookback_days=args.lookback_days,
            max_response_words=args.max_response_words,
        )
        output_records = write_jsonl(args.output, augmented)
    else:
        augmentation_receipt = {
            "skipped": True,
            "reason": "graph retrieval did not pass the frozen entity-recall gate",
        }
        output_records = 0
    full_report = {
        **report,
        "graph": graph_receipt(graph),
        "augmentation": augmentation_receipt,
        "output_records": output_records,
        "output": str(args.output),
    }
    write_json(args.report, full_report)
    console_report = {key: value for key, value in full_report.items() if key != "per_example"}
    print(json.dumps(console_report, indent=2, sort_keys=True))


def _augment_graph_retrieval(args: argparse.Namespace) -> None:
    train = list(read_jsonl(args.train))
    train_manifest = list(read_jsonl(args.train_manifest))
    evaluation = list(read_jsonl(args.eval))
    evaluation_manifest = list(read_jsonl(args.eval_manifest))
    transcripts = [
        row for path in args.transcript_input if path.exists() for row in read_jsonl(path)
    ]
    graph = TemporalRelationshipGraph.build(train, train_manifest, transcripts)
    lexical_index = TemporalBM25Index(retrieval_documents(train, train_manifest, []))
    augmented, receipt = augment_records_with_graph(
        evaluation,
        evaluation_manifest,
        graph,
        lexical_index,
        top_k=args.top_k,
        lookback_days=args.lookback_days,
        max_response_words=args.max_response_words,
    )
    output_records = write_jsonl(args.output, augmented)
    full_receipt = {
        **receipt,
        "graph": graph_receipt(graph),
        "output_records": output_records,
        "output": str(args.output),
    }
    write_json(args.receipt, full_receipt)
    print(json.dumps(full_receipt, indent=2, sort_keys=True))


def _export_graph_conditioned_sft(args: argparse.Namespace) -> None:
    train = list(read_jsonl(args.train))
    train_manifest = list(read_jsonl(args.train_manifest))
    transcripts = [
        row for path in args.transcript_input if path.exists() for row in read_jsonl(path)
    ]
    graph = TemporalRelationshipGraph.build(train, train_manifest, transcripts)
    records, manifest, receipt = build_graph_conditioned_training_set(
        train,
        train_manifest,
        graph,
        max_augmented_examples=args.max_augmented_examples,
        top_k=args.top_k,
        lookback_days=args.lookback_days,
        max_response_words=args.max_response_words,
    )
    written_records = write_jsonl(args.output, records)
    written_manifest = write_jsonl(args.manifest_output, manifest)
    full_receipt = {
        **receipt,
        "graph": graph_receipt(graph),
        "written_records": written_records,
        "written_manifest": written_manifest,
        "output": str(args.output),
        "manifest_output": str(args.manifest_output),
    }
    write_json(args.receipt, full_receipt)
    print(json.dumps(full_receipt, indent=2, sort_keys=True))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="predict-trump",
        description="Paper-only Trump action and mention-market forecasting research",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--json", dest="output_json", action="store_true")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    parser.add_argument("--no-color", action="store_true")
    parser.add_argument("--debug", action="store_true")
    subparsers = parser.add_subparsers(dest="command", required=True)

    collect = subparsers.add_parser("collect", help="collect and normalize public market data")
    collect.add_argument("--query", default="Trump say")
    collect.add_argument("--max-pages", type=int, default=20)
    collect.add_argument("--raw-output", type=Path, default=DEFAULT_RAW_PATH)
    collect.add_argument("--markets-output", type=Path, default=DEFAULT_MARKETS_PATH)
    collect.set_defaults(handler=_collect)

    active = subparsers.add_parser(
        "collect-active", help="snapshot open Trump mention markets for paper forecasts"
    )
    active.add_argument("--query", default="Trump say")
    active.add_argument("--max-pages", type=int, default=5)
    active.add_argument("--output", type=Path, default=DEFAULT_ACTIVE_MARKETS_PATH)
    active.set_defaults(handler=_collect_active)

    action_collect = subparsers.add_parser(
        "collect-actions",
        help="collect Trump-controlled action markets and build the action ontology",
    )
    action_collect.add_argument("--query", default="Trump")
    action_collect.add_argument("--max-pages", type=int, default=30)
    action_collect.add_argument("--raw-output", type=Path, default=DEFAULT_ACTION_RAW_PATH)
    action_collect.add_argument("--resolved-output", type=Path, default=DEFAULT_ACTION_HISTORY_PATH)
    action_collect.add_argument("--active-output", type=Path, default=DEFAULT_ACTIVE_ACTION_PATH)
    action_collect.add_argument(
        "--ontology-output", type=Path, default=DEFAULT_ACTION_ONTOLOGY_PATH
    )
    action_collect.set_defaults(handler=_collect_actions)

    action_baseline = subparsers.add_parser(
        "action-baseline",
        help="score chronological action-family and adaptive-horizon priors",
    )
    action_baseline.add_argument("--input", type=Path, default=DEFAULT_ACTION_HISTORY_PATH)
    action_baseline.add_argument("--train-fraction", type=float, default=0.8)
    action_baseline.add_argument("--prior-strength", type=float, default=8)
    action_baseline.add_argument(
        "--history-window-events", type=int, default=ACTION_BASELINE_HISTORY_WINDOW_EVENTS
    )
    action_baseline.add_argument("--include-signal-markets", action="store_true")
    action_baseline.add_argument("--output", type=Path, default=DEFAULT_ACTION_BASELINE_PATH)
    action_baseline.set_defaults(handler=_action_baseline)

    action_slates = subparsers.add_parser(
        "build-action-slates",
        help="build adaptive-horizon next-major-action slates and specialist prompts",
    )
    action_slates.add_argument("--active", type=Path, default=DEFAULT_ACTIVE_ACTION_PATH)
    action_slates.add_argument("--context", type=Path, default=DEFAULT_FORWARD_CONTEXT_PATH)
    action_slates.add_argument(
        "--graph-train",
        type=Path,
        default=Path("data/fireworks/v2/final-dialogue-train.jsonl"),
    )
    action_slates.add_argument(
        "--graph-train-manifest",
        type=Path,
        default=Path("data/fireworks/v2/final-dialogue-train.manifest.jsonl"),
    )
    action_slates.add_argument(
        "--graph-transcript-input",
        type=Path,
        action="append",
        default=[DEFAULT_GOVINFO_CORPUS_PATH],
    )
    action_slates.add_argument("--graph-top-k", type=int, default=3)
    action_slates.add_argument("--graph-lookback-days", type=int, default=3650)
    action_slates.add_argument("--max-candidates-per-horizon", type=int, default=6)
    action_slates.add_argument("--prompt-version", choices=("v1", "v2", "v3"), default="v3")
    action_slates.add_argument("--allow-post-cutoff-markets-for-audit", action="store_true")
    action_slates.add_argument("--allow-legacy-api-deadlines-for-audit", action="store_true")
    action_slates.add_argument("--slates-output", type=Path, default=DEFAULT_ACTION_SLATES_PATH)
    action_slates.add_argument("--prompts-output", type=Path, default=DEFAULT_ACTION_PROMPTS_PATH)
    action_slates.set_defaults(handler=_build_action_slates)

    action_experts = subparsers.add_parser(
        "run-action-experts",
        help="run the bounded Kimi specialist ensemble over action slates",
    )
    action_experts.add_argument("--input", type=Path, default=DEFAULT_ACTION_PROMPTS_PATH)
    action_experts.add_argument("--model", default=DEFAULT_MODEL)
    action_experts.add_argument("--max-tokens", type=int, default=700)
    action_experts.add_argument("--limit", type=int)
    action_experts.add_argument(
        "--service-tier", choices=("standard", "priority"), default="standard"
    )
    action_experts.add_argument(
        "--baseline-report", type=Path, default=DEFAULT_ACTION_BASELINE_PATH
    )
    action_experts.add_argument(
        "--predictions-output", type=Path, default=DEFAULT_ACTION_PREDICTIONS_PATH
    )
    action_experts.add_argument(
        "--report-output", type=Path, default=DEFAULT_ACTION_EXPERT_REPORT_PATH
    )
    action_experts.set_defaults(handler=_run_action_experts)

    action_aggregate = subparsers.add_parser(
        "aggregate-action-experts",
        help="pool specialist probability distributions into paper-only action forecasts",
    )
    action_aggregate.add_argument("--slates", type=Path, default=DEFAULT_ACTION_SLATES_PATH)
    action_aggregate.add_argument("--prompts", type=Path, default=DEFAULT_ACTION_PROMPTS_PATH)
    action_aggregate.add_argument(
        "--predictions", type=Path, default=DEFAULT_ACTION_PREDICTIONS_PATH
    )
    action_aggregate.add_argument("--minimum-experts", type=int, default=6)
    action_aggregate.add_argument(
        "--allow-legacy-unhashed-predictions-for-audit", action="store_true"
    )
    action_aggregate.add_argument("--allow-invalid-inputs-for-audit", action="store_true")
    action_aggregate.add_argument("--output", type=Path, default=DEFAULT_ACTION_FORECASTS_PATH)
    action_aggregate.set_defaults(handler=_aggregate_action_experts)

    paper_baseline = subparsers.add_parser(
        "paper-baseline", help="forecast open markets from resolved phrase history"
    )
    paper_baseline.add_argument("--history", type=Path, default=DEFAULT_MARKETS_PATH)
    paper_baseline.add_argument("--active", type=Path, default=DEFAULT_ACTIVE_MARKETS_PATH)
    paper_baseline.add_argument("--prior-strength", type=float, default=6)
    paper_baseline.add_argument("--output", type=Path, default=DEFAULT_PAPER_BASELINE_PATH)
    paper_baseline.set_defaults(handler=_paper_baseline)

    paper_evaluate = subparsers.add_parser(
        "paper-evaluate", help="score paper forecasts after their markets resolve"
    )
    paper_evaluate.add_argument("--forecasts", type=Path, default=DEFAULT_PAPER_BASELINE_PATH)
    paper_evaluate.add_argument("--resolved", type=Path, default=DEFAULT_MARKETS_PATH)
    paper_evaluate.add_argument("--output", type=Path, default=DEFAULT_PAPER_REPORT_PATH)
    paper_evaluate.set_defaults(handler=_paper_evaluate)

    forward_context = subparsers.add_parser(
        "build-forward-context",
        help="freeze cutoff-safe current context without showing market phrases to the model",
    )
    forward_context.add_argument("--posts", type=Path, default=DEFAULT_TRUTH_SOCIAL_PATH)
    forward_context.add_argument("--sources", type=Path, default=DEFAULT_FORWARD_SOURCES_PATH)
    forward_context.add_argument("--active", type=Path, default=DEFAULT_ACTIVE_MARKETS_PATH)
    forward_context.add_argument("--cutoff")
    forward_context.add_argument("--max-posts", type=int, default=12)
    forward_context.add_argument("--output", type=Path, default=DEFAULT_FORWARD_CONTEXT_PATH)
    forward_context.set_defaults(handler=_build_forward_context)

    sample_forward = subparsers.add_parser(
        "sample-forward", help="sample next-public-utterance forecasts from cutoff-safe context"
    )
    sample_forward.add_argument("--context", type=Path, default=DEFAULT_FORWARD_CONTEXT_PATH)
    sample_forward.add_argument("--model", default=DEFAULT_MODEL)
    sample_forward.add_argument("--samples", type=int, default=64)
    sample_forward.add_argument("--max-tokens", type=int, default=160)
    sample_forward.add_argument("--temperature", type=float, default=0.8)
    sample_forward.add_argument(
        "--service-tier", choices=("standard", "priority"), default="standard"
    )
    sample_forward.add_argument(
        "--output", type=Path, default=Path("data/paper/next-utterance-samples.jsonl")
    )
    sample_forward.set_defaults(handler=_sample_forward)

    project_forward = subparsers.add_parser(
        "project-forward-mentions",
        help="measure active phrases in next-utterance samples without claiming market equivalence",
    )
    project_forward.add_argument("--samples", type=Path, required=True)
    project_forward.add_argument("--active", type=Path, default=DEFAULT_ACTIVE_MARKETS_PATH)
    project_forward.add_argument(
        "--output", type=Path, default=Path("data/paper/next-utterance-mentions.jsonl")
    )
    project_forward.set_defaults(handler=_project_forward_mentions)

    sensitivity = subparsers.add_parser(
        "context-sensitivity",
        help="flag next-utterance phrase rates that swing across retrieval ablations",
    )
    sensitivity.add_argument("--projections", type=Path, nargs="+", required=True)
    sensitivity.add_argument("--max-stable-range", type=float, default=0.2)
    sensitivity.add_argument(
        "--output", type=Path, default=Path("artifacts/forward-context-sensitivity.json")
    )
    sensitivity.set_defaults(handler=_context_sensitivity)

    evaluate_parser = subparsers.add_parser("evaluate", help="run the chronological baseline")
    evaluate_parser.add_argument("--input", type=Path, default=DEFAULT_MARKETS_PATH)
    evaluate_parser.add_argument("--output", type=Path, default=DEFAULT_REPORT_PATH)
    evaluate_parser.add_argument("--train-fraction", type=float, default=0.8)
    evaluate_parser.set_defaults(handler=_evaluate)

    prices = subparsers.add_parser(
        "enrich-prices", help="reconstruct evaluation-set opening probabilities from trades"
    )
    prices.add_argument("--input", type=Path, default=DEFAULT_MARKETS_PATH)
    prices.add_argument("--output", type=Path, default=DEFAULT_PRICED_MARKETS_PATH)
    prices.add_argument("--train-fraction", type=float, default=0.8)
    prices.add_argument("--window-hours", type=float, default=6.0)
    prices.add_argument("--workers", type=int, default=8)
    prices.set_defaults(handler=_enrich_prices)

    export = subparsers.add_parser("export-sft", help="write Fireworks-compatible JSONL")
    export.add_argument("--input", type=Path, default=DEFAULT_MARKETS_PATH)
    export.add_argument("--output-directory", type=Path, default=DEFAULT_FIREWORKS_DIRECTORY)
    export.add_argument("--train-fraction", type=float, default=0.8)
    export.set_defaults(handler=_export_sft)

    auth = subparsers.add_parser("fireworks-auth", help="run a zero-spend auth check")
    auth.set_defaults(handler=_auth_check)

    transcripts = subparsers.add_parser(
        "collect-transcripts", help="collect official White House YouTube captions"
    )
    transcripts.add_argument("--min-duration", type=int, default=300)
    transcripts.add_argument("--workers", type=int, default=4)
    transcripts.add_argument("--limit", type=int)
    transcripts.add_argument("--video-manifest", type=Path, default=DEFAULT_VIDEO_MANIFEST_PATH)
    transcripts.add_argument("--caption-directory", type=Path, default=DEFAULT_CAPTION_DIRECTORY)
    transcripts.add_argument("--corpus-output", type=Path, default=DEFAULT_CORPUS_PATH)
    transcripts.set_defaults(handler=_collect_transcripts)

    utterance = subparsers.add_parser(
        "export-utterance-sft", help="create chronological next-utterance SFT records"
    )
    utterance.add_argument("--input", type=Path, default=DEFAULT_CORPUS_PATH)
    utterance.add_argument("--output-directory", type=Path, default=DEFAULT_FIREWORKS_DIRECTORY)
    utterance.add_argument("--train-fraction", type=float, default=0.8)
    utterance.add_argument("--context-words", type=int, default=160)
    utterance.add_argument("--target-words", type=int, default=48)
    utterance.set_defaults(handler=_export_utterance_sft)

    diarize = subparsers.add_parser(
        "diarize", help="transcribe one bounded audio file with ElevenLabs Scribe v2"
    )
    diarize.add_argument("--input", type=Path, required=True)
    diarize.add_argument("--output", type=Path, required=True)
    diarize.add_argument("--duration-seconds", type=float, required=True)
    diarize.set_defaults(handler=_diarize)

    archive = subparsers.add_parser(
        "collect-archive", help="collect labeled Trump Q-and-A from the official 2017-2021 archive"
    )
    archive.add_argument("--sitemap-batch-size", type=int, default=12)
    archive.add_argument("--article-batch-size", type=int, default=8)
    archive.add_argument("--manifest-output", type=Path, default=DEFAULT_ARCHIVE_MANIFEST_PATH)
    archive.add_argument("--corpus-output", type=Path, default=DEFAULT_ARCHIVE_CORPUS_PATH)
    archive.set_defaults(handler=_collect_archive)

    archive_dates = subparsers.add_parser(
        "enrich-archive-dates", help="restore exact or official month-precision archive dates"
    )
    archive_dates.add_argument("--input", type=Path, default=DEFAULT_ARCHIVE_CORPUS_PATH)
    archive_dates.add_argument("--manifest", type=Path, default=DEFAULT_ARCHIVE_MANIFEST_PATH)
    archive_dates.add_argument("--output", type=Path, default=DEFAULT_ARCHIVE_CORPUS_PATH)
    archive_dates.set_defaults(handler=_enrich_archive_dates)

    dialogue = subparsers.add_parser(
        "export-dialogue-sft", help="create chronological question-to-Trump-response SFT records"
    )
    dialogue.add_argument("--input", type=Path, default=DEFAULT_ARCHIVE_CORPUS_PATH)
    dialogue.add_argument("--output-directory", type=Path, default=DEFAULT_FIREWORKS_DIRECTORY)
    dialogue.add_argument("--train-fraction", type=float, default=0.9)
    dialogue.add_argument("--max-answer-words", type=int, default=160)
    dialogue.set_defaults(handler=_export_dialogue_sft)

    final_dialogue = subparsers.add_parser(
        "export-current-holdout-sft",
        help="train on history plus early current Q-and-A and hold out later current events",
    )
    final_dialogue.add_argument("--archive-input", type=Path, default=DEFAULT_ARCHIVE_CORPUS_PATH)
    final_dialogue.add_argument(
        "--current-input",
        type=Path,
        nargs="+",
        default=[DEFAULT_GOVINFO_CORPUS_PATH],
    )
    final_dialogue.add_argument(
        "--additional-train-input",
        type=Path,
        nargs="*",
        default=[DEFAULT_CURRENT_DIALOGUE_PATH],
        help=(
            "extra dialogue trains only before the frozen cutoff and becomes auxiliary eval after it"
        ),
    )
    final_dialogue.add_argument(
        "--output-directory", type=Path, default=DEFAULT_FIREWORKS_DIRECTORY
    )
    final_dialogue.add_argument("--current-train-fraction", type=float, default=0.75)
    final_dialogue.add_argument("--max-answer-words", type=int, default=160)
    final_dialogue.set_defaults(handler=_export_current_holdout_sft)

    retrieval = subparsers.add_parser(
        "retrieval-baseline", help="evaluate nearest historical question as an offline baseline"
    )
    retrieval.add_argument("--train", type=Path, required=True)
    retrieval.add_argument("--eval", type=Path, required=True)
    retrieval.add_argument("--limit", type=int)
    retrieval.add_argument(
        "--predictions-output",
        type=Path,
        default=Path("data/processed/dialogue-retrieval-predictions.jsonl"),
    )
    retrieval.add_argument(
        "--report-output",
        type=Path,
        default=Path("artifacts/dialogue-retrieval-report.json"),
    )
    retrieval.set_defaults(handler=_retrieval_baseline)

    balanced_eval = subparsers.add_parser(
        "balance-dialogue-eval",
        help="build a deterministic future evaluation slice balanced across source events",
    )
    balanced_eval.add_argument("--input", type=Path, required=True)
    balanced_eval.add_argument("--manifest", type=Path, required=True)
    balanced_eval.add_argument("--limit", type=int, default=100)
    balanced_eval.add_argument("--output", type=Path, required=True)
    balanced_eval.add_argument("--manifest-output", type=Path, required=True)
    balanced_eval.add_argument("--receipt", type=Path, required=True)
    balanced_eval.set_defaults(handler=_balance_dialogue_eval)

    combined_eval = subparsers.add_parser(
        "combine-dialogue-eval",
        help="concatenate frozen evaluation sets with auditable segment boundaries",
    )
    combined_eval.add_argument("--input", type=Path, nargs="+", required=True)
    combined_eval.add_argument("--manifest", type=Path, nargs="+", required=True)
    combined_eval.add_argument("--output", type=Path, required=True)
    combined_eval.add_argument("--manifest-output", type=Path, required=True)
    combined_eval.add_argument("--receipt", type=Path, required=True)
    combined_eval.set_defaults(handler=_combine_dialogue_eval)

    fireworks_eval = subparsers.add_parser(
        "fireworks-evaluate", help="run a capped, metered untuned-model dialogue evaluation"
    )
    fireworks_eval.add_argument("--input", type=Path, required=True)
    fireworks_eval.add_argument("--model", default=DEFAULT_MODEL)
    fireworks_eval.add_argument("--limit", type=int, default=100)
    fireworks_eval.add_argument("--max-tokens", type=int, default=160)
    fireworks_eval.add_argument(
        "--service-tier", choices=("standard", "priority"), default="priority"
    )
    fireworks_eval.add_argument(
        "--predictions-output",
        type=Path,
        default=Path("data/processed/fireworks-base-predictions.jsonl"),
    )
    fireworks_eval.add_argument(
        "--report-output",
        type=Path,
        default=Path("artifacts/fireworks-base-report.json"),
    )
    fireworks_eval.set_defaults(handler=_fireworks_evaluate)

    comparison = subparsers.add_parser(
        "compare-generations", help="run a paired bootstrap comparison on frozen predictions"
    )
    comparison.add_argument("--candidate", type=Path, required=True)
    comparison.add_argument("--baseline", type=Path, required=True)
    comparison.add_argument(
        "--manifest",
        type=Path,
        help="parallel evaluation manifest for source-event cluster bootstrapping",
    )
    comparison.add_argument("--bootstrap-samples", type=int, default=10_000)
    comparison.add_argument("--seed", type=int, default=614)
    comparison.add_argument("--start-index", type=int)
    comparison.add_argument("--end-index-exclusive", type=int)
    comparison.add_argument(
        "--output", type=Path, default=Path("artifacts/generation-comparison.json")
    )
    comparison.set_defaults(handler=_compare_generations)

    score = subparsers.add_parser(
        "score-generations", help="score a frozen prediction file with the current metric suite"
    )
    score.add_argument("--input", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    score.add_argument("--start-index", type=int)
    score.add_argument("--end-index-exclusive", type=int)
    score.set_defaults(handler=_score_generations)

    upload_dataset = subparsers.add_parser(
        "fireworks-upload-dataset", help="upload and validate a training dataset without training"
    )
    upload_dataset.add_argument("--input", type=Path, required=True)
    upload_dataset.add_argument("--prefix", default="trump-dialogue")
    upload_dataset.set_defaults(handler=_fireworks_upload_dataset)

    train_model = subparsers.add_parser(
        "fireworks-train", help="launch a budget-gated managed supervised fine-tuning job"
    )
    train_model.add_argument("--dataset", required=True)
    train_model.add_argument("--evaluation-dataset", required=True)
    train_model.add_argument("--estimated-token-count", type=int, required=True)
    train_model.add_argument("--output-model-id", default="trump-dialogue-qwen3-8b-v1")
    train_model.add_argument("--job-id", default="trump-dialogue-qwen3-8b-v1")
    train_model.add_argument("--epochs", type=int, default=2)
    train_model.add_argument("--base-model", default="accounts/fireworks/models/qwen3-8b")
    train_model.set_defaults(handler=_fireworks_train)

    training_job = subparsers.add_parser(
        "fireworks-job", help="inspect a fine-tuning job and reconcile terminal spend"
    )
    training_job.add_argument("--job-id", required=True)
    training_job.set_defaults(handler=_fireworks_job)

    tuned_eval = subparsers.add_parser(
        "fireworks-evaluate-tuned",
        help="create, evaluate, and always delete a bounded live-merge deployment",
    )
    tuned_eval.add_argument("--input", type=Path, required=True)
    tuned_eval.add_argument("--model", required=True)
    tuned_eval.add_argument("--limit", type=int, default=100)
    tuned_eval.add_argument("--max-tokens", type=int, default=160)
    tuned_eval.add_argument("--max-runtime-minutes", type=float, default=15)
    tuned_eval.add_argument(
        "--predictions-output",
        type=Path,
        default=Path("data/processed/final-dialogue-tuned-100-predictions.jsonl"),
    )
    tuned_eval.add_argument(
        "--report-output",
        type=Path,
        default=Path("artifacts/final-dialogue-tuned-100-report.json"),
    )
    tuned_eval.set_defaults(handler=_fireworks_evaluate_tuned)

    gaggles = subparsers.add_parser(
        "collect-gaggles", help="collect bounded, diarized current-era Trump press Q-and-A"
    )
    gaggles.add_argument("--video-manifest", type=Path, default=DEFAULT_VIDEO_MANIFEST_PATH)
    gaggles.add_argument("--transcript-directory", type=Path, default=DEFAULT_ELEVENLABS_DIRECTORY)
    gaggles.add_argument("--corpus-output", type=Path, default=DEFAULT_CURRENT_DIALOGUE_PATH)
    gaggles.add_argument("--limit", type=int)
    gaggles.set_defaults(handler=_collect_gaggles)

    govinfo = subparsers.add_parser(
        "collect-govinfo", help="collect official current speaker-labeled Trump press exchanges"
    )
    govinfo.add_argument("--start-date", default="2025-01-20")
    govinfo.add_argument("--end-date", default=datetime.now(UTC).date().isoformat())
    govinfo.add_argument("--batch-size", type=int, default=8)
    govinfo.add_argument("--manifest-output", type=Path, default=DEFAULT_GOVINFO_MANIFEST_PATH)
    govinfo.add_argument("--corpus-output", type=Path, default=DEFAULT_GOVINFO_CORPUS_PATH)
    govinfo.set_defaults(handler=_collect_govinfo)

    truth_social = subparsers.add_parser(
        "collect-truth-social", help="snapshot and normalize Trump's public Truth Social archive"
    )
    truth_social.add_argument("--raw-directory", type=Path, default=DEFAULT_TRUTH_SOCIAL_DIRECTORY)
    truth_social.add_argument("--output", type=Path, default=DEFAULT_TRUTH_SOCIAL_PATH)
    truth_social.add_argument("--receipt", type=Path, default=DEFAULT_TRUTH_SOCIAL_RECEIPT)
    truth_social.set_defaults(handler=_collect_truth_social)

    retrieval_context = subparsers.add_parser(
        "augment-retrieval", help="add leakage-safe historical dialogue and Truth Social context"
    )
    retrieval_context.add_argument("--train", type=Path, required=True)
    retrieval_context.add_argument("--train-manifest", type=Path, required=True)
    retrieval_context.add_argument("--eval", type=Path, required=True)
    retrieval_context.add_argument("--eval-manifest", type=Path, required=True)
    retrieval_context.add_argument("--posts", type=Path, default=DEFAULT_TRUTH_SOCIAL_PATH)
    retrieval_context.add_argument("--top-k", type=int, default=6)
    retrieval_context.add_argument("--lookback-days", type=int, default=730)
    retrieval_context.add_argument("--max-context-words", type=int, default=120)
    retrieval_context.add_argument(
        "--output", type=Path, default=Path("data/fireworks/final-dialogue-eval-retrieval.jsonl")
    )
    retrieval_context.add_argument(
        "--receipt", type=Path, default=Path("artifacts/temporal-retrieval-receipt.json")
    )
    retrieval_context.set_defaults(handler=_augment_retrieval)

    relationship_graph = subparsers.add_parser(
        "build-relationship-graph",
        help="build a dated, source-cited people and entity evidence graph",
    )
    relationship_graph.add_argument("--train", type=Path, required=True)
    relationship_graph.add_argument("--train-manifest", type=Path, required=True)
    relationship_graph.add_argument(
        "--transcript-input",
        type=Path,
        action="append",
        default=[DEFAULT_GOVINFO_CORPUS_PATH],
    )
    relationship_graph.add_argument(
        "--nodes-output", type=Path, default=Path("data/graph/nodes.jsonl")
    )
    relationship_graph.add_argument(
        "--edges-output", type=Path, default=Path("data/graph/edges.jsonl")
    )
    relationship_graph.add_argument(
        "--receipt", type=Path, default=Path("artifacts/relationship-graph-receipt.json")
    )
    relationship_graph.set_defaults(handler=_build_relationship_graph)

    graph_ablation = subparsers.add_parser(
        "graph-retrieval-ablation",
        help="compare one-hop temporal graph retrieval with cutoff-filtered BM25",
    )
    graph_ablation.add_argument("--train", type=Path, required=True)
    graph_ablation.add_argument("--train-manifest", type=Path, required=True)
    graph_ablation.add_argument("--eval", type=Path, required=True)
    graph_ablation.add_argument("--eval-manifest", type=Path, required=True)
    graph_ablation.add_argument(
        "--transcript-input",
        type=Path,
        action="append",
        default=[DEFAULT_GOVINFO_CORPUS_PATH],
    )
    graph_ablation.add_argument("--top-k", type=int, default=20)
    graph_ablation.add_argument("--context-top-k", type=int, default=6)
    graph_ablation.add_argument("--lookback-days", type=int, default=3650)
    graph_ablation.add_argument("--max-response-words", type=int, default=80)
    graph_ablation.add_argument(
        "--output",
        type=Path,
        default=Path("data/fireworks/final-dialogue-eval-graph.jsonl"),
    )
    graph_ablation.add_argument(
        "--report", type=Path, default=Path("artifacts/graph-retrieval-ablation.json")
    )
    graph_ablation.set_defaults(handler=_graph_retrieval_ablation)

    graph_context = subparsers.add_parser(
        "augment-graph-retrieval",
        help="add bounded one-hop relationship memory after an ablation has passed",
    )
    graph_context.add_argument("--train", type=Path, required=True)
    graph_context.add_argument("--train-manifest", type=Path, required=True)
    graph_context.add_argument("--eval", type=Path, required=True)
    graph_context.add_argument("--eval-manifest", type=Path, required=True)
    graph_context.add_argument(
        "--transcript-input",
        type=Path,
        action="append",
        default=[DEFAULT_GOVINFO_CORPUS_PATH],
    )
    graph_context.add_argument("--top-k", type=int, default=3)
    graph_context.add_argument("--lookback-days", type=int, default=3650)
    graph_context.add_argument("--max-response-words", type=int, default=40)
    graph_context.add_argument("--output", type=Path, required=True)
    graph_context.add_argument("--receipt", type=Path, required=True)
    graph_context.set_defaults(handler=_augment_graph_retrieval)

    graph_training = subparsers.add_parser(
        "export-graph-conditioned-sft",
        help="interleave original SFT data with strictly earlier compact relationship memory",
    )
    graph_training.add_argument("--train", type=Path, required=True)
    graph_training.add_argument("--train-manifest", type=Path, required=True)
    graph_training.add_argument(
        "--transcript-input",
        type=Path,
        action="append",
        default=[DEFAULT_GOVINFO_CORPUS_PATH],
    )
    graph_training.add_argument("--max-augmented-examples", type=int, default=4_000)
    graph_training.add_argument("--top-k", type=int, default=3)
    graph_training.add_argument("--lookback-days", type=int, default=3650)
    graph_training.add_argument("--max-response-words", type=int, default=40)
    graph_training.add_argument("--output", type=Path, required=True)
    graph_training.add_argument("--manifest-output", type=Path, required=True)
    graph_training.add_argument("--receipt", type=Path, required=True)
    graph_training.set_defaults(handler=_export_graph_conditioned_sft)
    from .cli_cohort import register_cohort
    from .cli_corpus import register_corpus
    from .cli_evaluation import register_evaluation
    from .cli_sources import register_sources

    register_sources(subparsers)
    register_corpus(subparsers)
    register_cohort(subparsers)
    register_evaluation(subparsers)
    return parser


def main(argv: list[str] | None = None) -> None:
    package_logger = logging.getLogger("predict_trump")
    for existing_handler in package_logger.handlers[:]:
        if getattr(existing_handler, "_predict_trump_cli_handler", False):
            package_logger.removeHandler(existing_handler)
    handler = _CurrentStderrHandler(sys.stderr)
    handler._predict_trump_cli_handler = True  # type: ignore[attr-defined]
    handler.setFormatter(logging.Formatter("%(levelname)s %(name)s %(message)s"))
    package_logger.addHandler(handler)
    package_logger.setLevel(logging.INFO)
    package_logger.propagate = False
    parser = build_parser()
    effective_argv = list(argv) if argv is not None else sys.argv[1:]
    try:
        args = parser.parse_args(effective_argv)
    except SystemExit as error:
        if error.code == 2 and "--json" in effective_argv:
            print(
                json.dumps(
                    terminal_receipt(
                        run_id=None,
                        status="failed",
                        receipt_path=None,
                        error_code="INVALID_INVOCATION",
                        retryable=False,
                        next_command="predict-trump --help",
                    ),
                    sort_keys=True,
                )
            )
        raise
    if args.debug:
        package_logger.setLevel(logging.DEBUG)
    handler: Any = args.handler
    try:
        result = handler(args)
    except OperatorError as error:
        package_logger.error("%s", error)
        if getattr(args, "output_json", False):
            print(json.dumps(error.as_receipt(), ensure_ascii=False, sort_keys=True))
        raise SystemExit(error.exit_code) from None
    except KeyboardInterrupt:
        receipt = terminal_receipt(
            run_id=None,
            status="interrupted",
            receipt_path=None,
            error_code="INTERRUPTED",
            retryable=True,
            next_command=None,
        )
        package_logger.error("INTERRUPTED: operation stopped after the last committed checkpoint")
        if getattr(args, "output_json", False):
            print(json.dumps(receipt, sort_keys=True))
        raise SystemExit(130) from None
    except UnknownSchemaVersionError as error:
        if getattr(args, "debug", False):
            raise
        package_logger.error("UNKNOWN_SCHEMA_VERSION cause=%s", str(error))
        if getattr(args, "output_json", False):
            print(
                json.dumps(
                    terminal_receipt(
                        run_id=None,
                        status="failed",
                        receipt_path=None,
                        error_code="UNKNOWN_SCHEMA_VERSION",
                        retryable=False,
                        next_command="predict-trump doctor",
                        details={"cause": str(error)},
                    ),
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )
        raise SystemExit(5) from None
    except (FileNotFoundError, TypeError, ValueError) as error:
        if getattr(args, "debug", False):
            raise
        package_logger.error("INVALID_CONFIGURATION cause=%s", str(error))
        if getattr(args, "output_json", False):
            print(
                json.dumps(
                    terminal_receipt(
                        run_id=None,
                        status="failed",
                        receipt_path=None,
                        error_code="INVALID_CONFIGURATION",
                        retryable=False,
                        next_command="predict-trump doctor",
                        details={"cause": str(error)},
                    ),
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )
        raise SystemExit(2) from None
    if isinstance(result, dict):
        human_output = result.pop("_human_output", None)
        if human_output is not None and not getattr(args, "output_json", False):
            print(human_output)
            return
        print(
            json.dumps(
                result,
                ensure_ascii=False,
                indent=None if getattr(args, "output_json", False) else 2,
                sort_keys=True,
            )
        )


if __name__ == "__main__":
    main()
