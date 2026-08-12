# Predict Trump

Research prototype for forecasting resolved Trump mention markets without future-data
leakage. The operating mode is paper trading only.

The primary objective is a [behavioral next-utterance model](docs/architecture.md). Mention-market
forecasting is its first externally scored downstream test. The ranked source and temporal
retrieval policy is in [the data source register](docs/data-sources.md). Frozen benchmark results
and model-selection evidence are in [the results report](docs/results.md).

## Current verdict

Kimi K2.6 with compact relationship memory is the best measured next-reply system on the frozen
chronological evaluation. Its graph context nearly doubled proper-name recall. A graph-conditioned
Qwen3 8B tune completed and was evaluated, but it remained too terse and scored significantly
worse on unigram overlap and proper-name recall. The prediction-market backtest found no model edge
over opening prices. Everything remains paper-only and observe-only.

The relationship-memory layer indexes people,
organizations, geopolitical entities, questions, answers, and public events without asserting
private friendship or influence. A compact three-item memory packet improved held-out proper-name
recall from 0.0882 to 0.1797, with a source-event clustered 95% delta interval of 0.0185 to 0.1736.

## Product sanity check

- **Question:** can information available before an event improve on naive mention-market
  forecasts and, eventually, the market's own early probability?
- **Smallest useful loop:** collect resolved markets, split whole events by time, beat simple
  baselines, then fine-tune only if the held-out result justifies it.
- **User:** a researcher who needs a probability, its evidence cutoff, and an auditable
  backtest. An entertaining Trump impersonation is not a forecasting result.
- **Feasibility:** Polymarket exposes public event, market, outcome, and trade data. Historical
  speeches and posts are the harder enrichment layer and must be timestamped before the event.
- **Go-to-market:** none yet. A public paper-trading track record is the proof artifact. Claims
  about profit wait for forward results after fees and spread.

## Hard safety boundaries

- Total Fireworks budget: **$100 maximum**.
- Paid calls are gated behind offline benchmark and data-quality checks.
- Maximum first paid training job: **$10 estimated cost**.
- Paper trading only. No wallet, order-placement, deposit, or withdrawal code.
- A fine-tuned deployment may exist only inside the bounded evaluation command's `try/finally`
  window. It is deleted immediately after evaluation and capped at 15 minutes from creation,
  including provisioning and inference.
- `.env.local` is ignored. Secrets are loaded only inside the process that needs them.

The machine-readable policy is in [`config/budget.json`](config/budget.json). Actual and reserved
spend comes only from `artifacts/spend-ledger.jsonl`; it is not duplicated in static configuration.
Paid actions must append a receipt before another paid action is considered.

## Setup

```bash
uv sync
```

Create `.env.local` from `.env.example` and provide `FIREWORKS_API_KEY` and
`ELEVENLABS_API_KEY`. Do not commit it.

## Offline pipeline

```bash
uv run predict-trump collect --query "Trump say" --max-pages 20
uv run predict-trump collect-active
uv run predict-trump paper-baseline
uv run predict-trump paper-evaluate
uv run predict-trump build-forward-context
uv run predict-trump sample-forward
uv run predict-trump project-forward-mentions --samples data/paper/next-utterance-kimi-k2p6-64.jsonl
uv run predict-trump context-sensitivity --projections data/paper/*k2p6*-mentions.jsonl
uv run predict-trump enrich-prices
uv run predict-trump evaluate --input data/processed/resolved-mention-markets-priced.jsonl
uv run predict-trump export-sft
uv run predict-trump collect-transcripts
uv run predict-trump collect-archive
uv run predict-trump collect-govinfo
uv run predict-trump collect-truth-social
uv run predict-trump collect-gaggles --limit 20
uv run predict-trump export-utterance-sft
uv run predict-trump export-dialogue-sft
uv run predict-trump export-current-holdout-sft
uv run predict-trump balance-dialogue-eval --input data/fireworks/final-dialogue-eval.jsonl --manifest data/fireworks/final-dialogue-eval.manifest.jsonl --limit 100 --output data/fireworks/final-dialogue-eval-balanced-100.jsonl --manifest-output data/fireworks/final-dialogue-eval-balanced-100.manifest.jsonl --receipt artifacts/final-dialogue-eval-balanced-100-receipt.json
uv run predict-trump build-relationship-graph --train data/fireworks/v2/final-dialogue-train.jsonl --train-manifest data/fireworks/v2/final-dialogue-train.manifest.jsonl
uv run predict-trump graph-retrieval-ablation --train data/fireworks/v2/final-dialogue-train.jsonl --train-manifest data/fireworks/v2/final-dialogue-train.manifest.jsonl --eval data/fireworks/v2/final-dialogue-combined-balanced-200.jsonl --eval-manifest data/fireworks/v2/final-dialogue-combined-balanced-200.manifest.jsonl
```

`export-current-holdout-sft` keeps the primary GovInfo holdout frozen and writes post-cutoff
additional-source examples to `final-dialogue-auxiliary-eval.jsonl` for a separate robustness
check. It never mixes those examples into training.

Outputs:

- `data/raw/polymarket-events.jsonl`: one public Polymarket event per line.
- `data/processed/resolved-mention-markets.jsonl`: normalized resolved binary markets.
- `data/processed/resolved-mention-markets-priced.jsonl`: evaluation rows enriched with an
  opening six-hour Yes-probability VWAP reconstructed from public trades.
- `data/paper/phrase-history-forecasts.jsonl`: timestamped, no-order forecasts for currently
  open mention markets using the rolling historical phrase baseline. These are marked
  `observe_only` because that baseline has not beaten the market-price holdout.
- `artifacts/paper-evaluation.json`: resolution coverage and model-versus-market Brier and log
  loss once those forecast markets appear in a later resolved snapshot.
- `data/paper/forward-context.json`: a cutoff-safe current-situation bundle. Active market phrases
  are counted for later evaluation but withheld from the model context to prevent prompt priming.
- `artifacts/baseline-report.json`: time-split metrics and data-quality receipts.
- `data/fireworks/train.jsonl` and `eval.jsonl`: OpenAI-compatible chat records.
- `data/fireworks/*.manifest.jsonl`: IDs and dates kept outside the training payload for audit.
- `data/utterance/whitehouse-trump-corpus.jsonl`: official-video captions with dates and sources.
- `data/utterance/trump-white-house-archive.jsonl`: labeled reporter/Trump turns from the
  official 2017-2021 White House archive.
- `data/utterance/govinfo-current-dialogue.jsonl`: official current, human-edited presidential
  press exchanges from GovInfo.
- `data/utterance/truth-social-posts.jsonl`: immutable-cutoff Trump posts for retrieval. Mutable
  engagement totals are deliberately excluded.
- `data/fireworks/next-utterance-*.jsonl`: chronological behavioral SFT records.
- `data/fireworks/final-dialogue-*.jsonl`: deduplicated historical plus current Q-and-A, with
  GovInfo defining the frozen chronology. Diarized video is admitted only as extra training data
  before that cutoff, so later video collection cannot move or enter the holdout.

The split is by whole event and chronological event end time. Markets from one speech cannot
land on both sides of the split.

## What this does not prove

The frozen benchmark measures likely next replies to known reporter questions. It does not prove
that the system can predict the topic of an unprompted future appearance, or that it can beat a
prediction market after fees and spread. Schedule, venue, audience, posts, and current news remain
cutoff-sensitive inputs. They need separate forward evaluation before they can be trusted, and a
weekly market probability must not be treated as equivalent to a next-utterance sample rate.

## Sources

- [Polymarket API overview](https://docs.polymarket.com/api-reference/introduction)
- [Polymarket market discovery](https://docs.polymarket.com/market-data/fetching-markets)
- [Fireworks supervised fine-tuning](https://docs.fireworks.ai/fine-tuning/fine-tuning-models)
- [Fireworks REST authentication](https://docs.fireworks.ai/api-reference/introduction)
