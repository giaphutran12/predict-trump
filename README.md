# Predict Trump

Research prototype for forecasting Donald Trump's next meaningful, market-compatible action
without future-data leakage. The operating mode is paper trading only.

## Two-minute offline verification

Install dependencies first with `uv sync`. After dependencies are installed, no API key or network
connection is required for the commands below. They verify the source policy, fixture collectors,
bitemporal evidence lookup, rebuildable index, and frozen sparse ablation.

```bash
DEMO_DIR="$(mktemp -d)"
uv run predict-trump doctor --workspace "$DEMO_DIR" --json
uv run predict-trump sources list --workspace "$DEMO_DIR" --json
uv run predict-trump corpus demo --workspace "$DEMO_DIR" --json
uv run predict-trump cohort status --fixture tests/fixtures/cohort-smoke --json
uv run predict-trump artifacts inspect "$DEMO_DIR/artifacts/demo/receipt.json" --json
uv run predict-trump --version
```

See [the guided quickstart](docs/quickstart.md), [CLI reference](docs/cli.md), and
[artifact map](docs/artifacts.md). Credentials are optional and belong only to explicitly invoked
provider or live-source commands.

The primary objective is an [adaptive-horizon action forecaster](docs/architecture.md). The
next-utterance model and temporal relationship graph are evidence components, not the final
product. The ranked source and temporal retrieval policy is in
[the data source register](docs/data-sources.md). Frozen benchmark and forward-paper results are
in [the results report](docs/results.md).

## Current verdict

The action ontology is useful for organizing evidence; its probability baseline did not clear the
major-action gate. The earlier static future split was not forecast-time safe: 157 of 560 future
contracts opened before at least one label in the nominal training split was actually known. The
replacement benchmark admits a historical label only when `market_closed_at <= market_opened_at`
for the target contract and uses the latest 100 resolved events. On the same 560 contracts,
cutoff-safe climatology scored 0.1770 Brier, action family scored 0.1919, and family plus deadline
bucket scored 0.1867. Both promotion gates still fail. The earlier apparent lift on 9,361 rows came
from a corpus dominated by speech-word markets and is not promotion evidence for the primary
product.

The first frozen action snapshot produced one 7-day slate and one 30-day slate. Both legacy v1
distributions selected `no_major_action`, which means none of the listed candidates, not that Trump
will do nothing. Those first-action distributions are not directly comparable with independent
Polymarket probabilities by deadline, and 7 of 12 model responses drifted from their assigned
specialist identity. A later audit also found that its market snapshot was 14 hours newer than the
stated context cutoff and its response rows predated prompt hashes. It is now explicitly
`valid_forward_forecast=false`, `paper_action=observe_invalid_audit_only`, `actionable=false`, and
`order_placed=false`. The default v3 contract forecasts every market independently and fails closed
on cutoff or prompt-hash drift.

Kimi K2.6 with compact relationship memory remains the best measured next-reply component. Its
graph context nearly doubled proper-name recall. The graph-conditioned Qwen3 8B fine-tune remained
too terse and was rejected. The older mention-market backtest also found no edge over opening
prices.

The relationship-memory layer indexes people,
organizations, geopolitical entities, questions, answers, and public events without asserting
private friendship or influence. A compact three-item memory packet improved held-out proper-name
recall from 0.0882 to 0.1797, with a source-event clustered 95% delta interval of 0.0185 to 0.1736.

## Product sanity check

- **Question:** can cutoff-safe behavioral, relationship, event, and market evidence forecast the
  next meaningful Trump action better than simple historical priors and current market prices?
- **Smallest useful loop:** learn an action ontology from resolved markets, create a small action
  slate, issue timestamped independent paper probabilities, then score them after resolution.
- **User:** a researcher who needs a probability, its evidence cutoff, and an auditable
  backtest. An entertaining Trump impersonation is not a forecasting result.
- **Feasibility:** Polymarket exposes public event, market, outcome, and trade data. Historical
  speeches, posts, relationships, schedules, and world events are enrichment layers and must be
  timestamped before the cutoff.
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

Optional paid-provider commands may load `FIREWORKS_API_KEY` or `ELEVENLABS_API_KEY` from a local
ignored environment file. The offline longitudinal-evidence path does not need either credential.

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
uv run predict-trump collect-actions --query Trump --max-pages 30
uv run predict-trump action-baseline
uv run predict-trump build-forward-context
uv run predict-trump build-action-slates --max-candidates-per-horizon 6
uv run predict-trump run-action-experts --service-tier standard --max-tokens 700
uv run predict-trump aggregate-action-experts --minimum-experts 6
```

`run-action-experts` is the only paid command in this action loop. It is budget-reserved before
the first request. The current frozen run cost $0.068385. Its reconstructed v1 prompt artifact is
committed alongside the raw responses. Current v3 prompts bind specialist identity, use independent
binary probabilities, and record a SHA-256 hash in future prediction rows. Changing candidates
changes the slate ID, and
aggregation fails closed rather than joining predictions to a different question.

The paid v1 run occurred before the major-only scope audit exposed the failed gate. It is retained
as a paper research receipt, not justification for another paid run. `run-action-experts` now
fails closed while `artifacts/action-baseline.json` reports that failed major-action gate.
The audit-only `--allow-*-for-audit` flags exist only to reconstruct that invalid legacy receipt;
normal forecast generation rejects post-cutoff markets and unhashed predictions.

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
- `data/processed/resolved-action-markets.jsonl`: normalized historical Trump-controlled action
  questions used for chronological evaluation.
- `data/paper/active-action-markets.jsonl`: an immutable public-market snapshot for candidate
  discovery, with no order path.
- `data/paper/action-slates.jsonl`: adaptive-horizon candidate sets. Candidates may co-occur; the
  residual outcome means none of the listed actions.
- `data/paper/action-expert-predictions.jsonl`: specialist probability distributions with cited
  evidence IDs and response-audit metadata.
- `data/paper/action-forecasts.jsonl`: pooled, human-readable paper forecasts, market gaps, expert
  disagreement, and explicit non-actionability flags.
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

The frozen next-reply benchmark measures likely answers to known reporter questions. The action
baseline measures historical market categories. Neither proves that the live ensemble can predict
an unprompted future action or beat a market after fees and spread. The first two forward slates
are observations awaiting resolution, not validation. Schedule, venue, audience, posts, and
current news remain cutoff-sensitive inputs.

## Sources

- [Polymarket API overview](https://docs.polymarket.com/api-reference/introduction)
- [Polymarket market discovery](https://docs.polymarket.com/market-data/fetching-markets)
- [Polymarket events and negative-risk markets](https://docs.polymarket.com/concepts/markets-events)
- [Stanford self-report grounded agents, current paper](https://arxiv.org/abs/2411.10109)
- [Fireworks supervised fine-tuning](https://docs.fireworks.ai/fine-tuning/fine-tuning-models)
- [Fireworks REST authentication](https://docs.fireworks.ai/api-reference/introduction)
