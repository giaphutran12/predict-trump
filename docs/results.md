# Frozen results

## Longitudinal evidence v1 implementation receipt

Releases 1 and 2 now have a credential-free fixture proof spanning GovInfo CPD and Federal Register
presidential documents, Evidence v2 normalization, bitemporal lookup, deterministic SQLite rebuild,
eligible-manifest BM25, and a matched sparse retrieval ablation. The demo is an operational and
leakage-integrity receipt only. Its tiny synthetic outcomes do not establish forecasting lift and
cannot open paid inference or a scored cohort.

The cohort lifecycle is shadow-only. It exhaustively paginates active markets rather than sampling
ranked search, records timing and first-observation classification hashes, and stores no scored
forecast. Outcomes become training labels only at authoritative `finalized_at`. Unresolved targets
are excluded from proper scores and reported with coverage plus best and worst diagnostic bounds.

The development gate remains closed unless a frozen real-data receipt shows at least 0.005 lower
event-equal-weighted Brier score and a cluster-bootstrap upper bound below zero. No such claim is
made by the offline demo.

## Operational verdict

The primary product target is now the next meaningful action. A scope-corrected historical
baseline failed its offline gate, and the first live ensemble did not earn trust. It remains a
timestamped but invalid audit artifact, not a forward forecast or evidence for paid expansion.

The next-reply benchmark and compact relationship graph remain useful evidence components. Kimi
K2.6 is still the best measured next-reply system, but that does not make it a validated action
forecaster or trading system.

Kimi K2.6 is the current operational winner for next-reply prediction. It beat the untuned
Qwen3 8B baseline on the primary event-balanced holdout, remained coherent in forward sampling,
and avoided the severe short-answer collapse observed in the first fine-tune. This is a model
selection result, not a trading claim.

The compact relationship-memory system is the measured winner. It nearly doubled proper-name
recall over the same Kimi K2.6 model without graph context. The graph-conditioned Qwen3 8B
fine-tune completed and served all 200 frozen examples, but it did not convert the graph evidence
into better predictions. It remained too terse and was rejected.

Total conservatively committed provider spend at the end of the experiment is **$23.655621**,
against the $100 hard cap. No real-money trading path exists in the repository.

## Next-action baseline

The action collector inspected 1,500 public Polymarket events at
`2026-08-12T11:00:34.209684+00:00`. It recognized 9,898 direct Trump-action and behavioral-signal
markets, including 9,361 resolved rows across 11 families. The primary benchmark excludes speech
content and social-post markets, leaving 1,626 resolved major-action questions. Its outer
evaluation split keeps whole events together and cuts at 2025-12-31.

The original static split was not safe at forecast time. For 157 of the 560 evaluation contracts,
at least one label in the nominal training split had not closed when the target contract opened.
The replacement benchmark reconstructs history for every target independently. It admits a label
only when `market_closed_at <= market_opened_at`, then keeps the latest 100 resolved events. That
window was selected on a 219-row development slice inside the outer training period. Outer-holdout
labels never enter another outer-holdout forecast, even after they close. The frozen outer holdout
was evaluated once after the method and tests were fixed.

| Forecast | Future rows | Brier score | Log loss | Accuracy |
|---|---:|---:|---:|---:|
| Coin flip | 560 | 0.2500 | 0.6931 | 0.2214 |
| Cutoff-safe 100-event climatology | 560 | **0.1770** | **0.5416** | 0.7786 |
| Cutoff-safe action-family prior | 560 | 0.1919 | 0.5983 | 0.7625 |
| Cutoff-safe action family plus deadline bucket | 560 | 0.1867 | 0.5882 | **0.7821** |

Both promotion gates fail because neither cutoff-safe action-family forecast beats cutoff-safe
climatology. The old static metrics, 0.1724 climatology, 0.1838 action family, and 0.1776 family plus
horizon, remain in the machine-readable report under `legacy_static_metrics_not_for_promotion` for
audit only. On the broader 9,361-row diagnostic that includes word and post markets, family prior
improved Brier from 0.2303 to 0.2219. That result describes behavioral signal markets and is not
transferred to the major-action product. Adaptive horizons remain useful for selecting when to
forecast, but are not credited with calibration lift.

## First forward action forecast

The frozen context cutoff is `2026-08-11T20:59:09.865086+00:00`. Six Kimi K2.6 specialist roles
scored each slate once at a total cost of $0.068385.

This call was made after the broad diagnostic passed but before the major-only scope audit. The
audit invalidated the promotion decision. The run is preserved because deleting an inconvenient
result would damage the paper trail; no repeat or paid expansion is justified.

A later cutoff audit found two additional invalidators. The market snapshot was observed at
`2026-08-12T11:00:34.209684+00:00`, about 14 hours after the stated context cutoff, and the legacy
prediction rows did not record prompt hashes at request time. Parent-event deadlines had also been
preferred over child-market deadlines, and API timestamps did not honor ET deadlines stated in the
rules. Either error could omit or close candidates at the wrong time. The stored
reports now say `valid_forward_forecast=false` and `observe_invalid_audit_only`. Future code prefers
rule-derived deadlines, then child deadlines, rejects post-cutoff market snapshots, and verifies
each response against the exact prompt SHA-256 before aggregation.

| Invalid legacy horizon | Highest-probability v1 output | First-action probability | Independent market reference |
|---|---|---:|---|
| Next 7 days | None of the listed actions | 0.8827 | UFC 330 attendance market: 0.0550 |
| Next 30 days | None of the listed actions | 0.3278 | Putin meeting market: 0.0155 |

These are not profitable-edge claims. Four of six monthly responses and three of six weekly
responses reported a different specialist identity from the one assigned. One monthly response
cited an unknown evidence ID. The monthly maximum expert probability range was 0.54. The
aggregator binds the requested identity, logs the drift, penalizes its weight, and keeps the output
`actionable=false`. New prompts now explicitly require the assigned identity, but the paid run was
not repeated merely to improve presentation. The original v1 messages were reconstructed from the
frozen slate and retained as the prompt artifact. The legacy prediction rows predate prompt hashes;
v2 and v3 record a SHA-256 prompt binding at request time.

The legacy v1 ensemble assigned 0.2107 to a Putin meeting being the first listed action, while the
market assigned 0.0155 to that meeting occurring at all by its deadline. Those are different
contracts and are not an edge calculation. It is still a context-sensitivity warning because
several correlated experts reacted to the same recent evidence. Default v3 prompts now request
independent occurrence probabilities, which can be compared question-for-question after they have
a forward outcome history.

## Model-selection contract

The primary generation exam contains 100 examples selected deterministically from 74 GovInfo
source events dated 2026-03-03 through 2026-07-01. Every source event contributes one or two
examples. None of these examples appears in training, and exact train/evaluation duplicates are
removed before export. Paired uncertainty intervals resample source events as clusters.

Scores are lexical because the target is the next statement actually spoken, not merely a
plausible statement in the same style. Content unigram F1 removes standard English stop words.
Number and proper-name recall are reported separately.

## Data freeze

- Training: 24,348 unique reporter-response examples from 553 official archive transcripts,
  334 pre-cutoff GovInfo transcripts, and 51 pre-cutoff diarized White House gaggles.
- Primary holdout: 2,508 examples from 74 later GovInfo transcripts.
- Auxiliary holdout: 952 examples from 20 later diarized gaggles, dated 2026-03-11 through
  2026-08-02.
- Frozen cutoff: 2026-03-03. Later Scribe collection cannot move this date or enter training.
- Exact duplicate removals: 250 within training, 7 across train and primary evaluation, and 19
  across prior data and auxiliary evaluation.

The Scribe collection accepted 71 of 79 targeted events and produced 3,568 reporter-to-Trump
pairs. Two events failed the speaker-dominance quality gate. Six late videos could not be
downloaded within bounded retries; all six are auxiliary-evaluation gaps, not training gaps.

| Model | Unigram F1 | Content F1 | Bigram F1 | ROUGE-L | Number recall | Name recall |
|---|---:|---:|---:|---:|---:|---:|
| Nearest historical question | 0.0805 | 0.0367 | 0.0087 | 0.0625 | 0.0000 | 0.0000 |
| Untuned Qwen3 8B | 0.1120 | 0.0704 | 0.0171 | 0.0797 | 0.0125 | 0.0600 |
| Kimi K2.6 | **0.1454** | **0.0852** | **0.0382** | **0.1029** | **0.1167** | **0.0800** |

Against untuned Qwen3 8B, Kimi K2.6 improves unigram F1 by 0.0333 with a source-event clustered
95% interval of 0.0091 to 0.0594. Its ROUGE-L improvement is 0.0232 with an interval of 0.0048 to
0.0444. The content-score difference is positive but not yet conclusive: 0.0148 with an interval
of -0.0059 to 0.0361.

## First fine-tune result

The two-epoch Qwen3 8B tune is rejected as the operational winner. It did learn the response task:
on the primary holdout, ROUGE-L rose from 0.0797 to 0.1227 versus untuned Qwen, with a clustered
95% delta interval of 0.0042 to 0.0863. However, mean output length collapsed from 45.8 words to
11.1 words. Unigram and content-score gains over untuned Qwen were inconclusive, while number and
name recall declined.

Against the Kimi run on the same 200 examples, the tune's aggregate unigram F1 was 0.1160 versus
0.1458 and proper-name recall was 0.0196 versus 0.0882. The name-recall decline was significant.
The tune did not improve content F1. This result justified exactly one narrow follow-up: one epoch
on the expanded corpus with Qwen3.5 9B, aimed at avoiding two-epoch short-answer collapse.

## Second fine-tune result

The one-epoch Qwen3.5 9B job completed on 24,348 examples and 6,029,400 provider-counted tokens.
Its conservative training charge was $3.0147. The output model is
`accounts/giaphutran012/models/trump-dialogue-qwen3p5-9b-v2`.

The experiment is operationally inconclusive because the only permitted evaluation deployment
failed before serving an inference request. The failed deployment existed for 158.997 seconds,
cost $0.309161, and was deleted by the evaluation guard. The same provider error also prevented a
Qwen3.5 9B base-model control in two bounded attempts, so this failure does not establish that the
fine-tuned weights are worse than Kimi. It establishes that the tested Fireworks deployment path
was not usable for a reproducible model-selection decision on 2026-08-12.

No further retry or fine-tune is justified from the present evidence. A future re-evaluation may
reuse the frozen 200-case exam after Fireworks resolves the deployment failure, without changing
training data or selection criteria.

## Retrieval decision

Cutoff-filtered BM25 context did not produce a proven lift over Kimi without retrieval on the
earlier frozen experiment. Its unigram change was -0.0017 and its ROUGE-L change was +0.0051, with
both 95% intervals crossing zero. A knowledge graph was therefore deferred at that stage until its
own frozen retrieval test could clear a predeclared gate.

### Temporal relationship-memory follow-up

The evidence-gated follow-up passed. The graph contains 1,690 person identities and 5,741 other
entity or organization identities over 24,348 historical exchanges, connected by 87,439 dated,
source-cited `asked_about` and `responded_with_entity` edges. It does not encode inferred friendship
or influence.

On the frozen 200-case exam, 42 examples contained a graph-known entity in the real response that
was absent from the prompt. BM25 recalled 46.4% of those entities at 20; one-hop graph retrieval
recalled 63.4%, a 17.0 percentage-point macro lift. It cleared the predeclared 5-point gate.

A large six-item context packet improved several aggregate point estimates but hurt the primary
source split. Reducing the packet to three 40-word evidence excerpts produced the useful result:

| Kimi K2.6 context | Unigram F1 | Bigram F1 | ROUGE-L | Number recall | Name recall |
|---|---:|---:|---:|---:|---:|
| No relationship memory | 0.1458 | 0.0288 | 0.0978 | 0.0215 | 0.0882 |
| Compact relationship memory | **0.1483** | **0.0400** | **0.1094** | **0.0253** | **0.1797** |

The name-recall delta was +0.0915 with a source-event clustered 95% interval of +0.0185 to
+0.1736. Unigram, bigram, and ROUGE-L point estimates improved, but their full-set intervals still
crossed zero. On the later diarized-video half, bigram F1 and ROUGE-L improved significantly.

### Graph-conditioned fine-tune result

The one-epoch graph-conditioned Qwen3 8B tune used all 24,348 original examples plus 3,662
deterministically interleaved graph-conditioned examples. Every injected evidence item was
strictly earlier than the example it conditioned. The 28,010-example dataset contained 10,328,700
provider-counted tokens. Fireworks reported an estimated training charge of $4.749630; the local
ledger conservatively retained the full $5.164350 reservation.

The model served all 200 frozen examples, and its temporary H100 deployment was deleted. It did
not beat either the earlier Qwen3 8B tune or Kimi with compact graph context:

| Frozen 200-case system | Words | Unigram F1 | Bigram F1 | ROUGE-L | Number recall | Name recall |
|---|---:|---:|---:|---:|---:|---:|
| Kimi K2.6 plus compact graph | 49.1 | **0.1483** | **0.0400** | **0.1094** | **0.0253** | **0.1797** |
| Graph-conditioned Qwen3 8B | 19.7 | 0.1112 | 0.0279 | 0.1078 | 0.0000 | 0.0196 |

Against Kimi with compact graph context, the tuned model's unigram delta was -0.0370 with a
source-event clustered 95% interval of -0.0680 to -0.0027. Its proper-name recall delta was
-0.1601 with an interval of -0.2578 to -0.0692. The new tune partially recovered answer length
from the earlier tune's 11.1 words, but it did not recover content or entity fidelity. It is a
failed candidate, not the operational model.

## Prediction-market result

On the later half of a nested chronological market holdout, the six-hour opening market price
remains the strongest probability forecast:

| Forecast | Brier score | Log loss | Accuracy |
|---|---:|---:|---:|
| Opening market probability | **0.1363** | **0.4208** | **0.8124** |
| Best tested model blend by Brier | 0.1406 | 0.4428 | 0.8124 |
| Rolling phrase blend | 0.1445 | 0.4578 | 0.8124 |

No trading edge is claimed. All current forecasts are marked `observe_only`, `actionable=false`,
and `order_placed=false`.

## Forward robustness

Kimi K3 was rejected for live multi-sampling after producing unrelated code, mathematics, and
non-English continuations in many of 64 samples. Kimi K2.6 remained coherent, but its projected
next-utterance probability for saying "Ballroom" moved from 0 of 64 samples to 57 of 64 after one
current-news item was added. That 0.8906 context range is marked unstable and non-actionable. A
next-utterance sample rate is never compared directly with a weekly or monthly market price.
