# Frozen results

## Operational verdict

Kimi K2.6 is the current operational winner for next-reply prediction. It beat the untuned
Qwen3 8B baseline on the primary event-balanced holdout, remained coherent in forward sampling,
and avoided the severe short-answer collapse observed in the first fine-tune. This is a model
selection result, not a trading claim.

The second fine-tune completed successfully but could not be scored. Fireworks returned the same
provider-side `INTERNAL` error on its single bounded Qwen3.5 9B deployment attempt that it returned
on both untuned control attempts. The deployment failed before inference, generated zero examples,
and was deleted. No retry was made. An independent account query found zero remaining
`trump-eval-*` deployments.

Total committed provider spend at the end of the experiment is **$16.425695**, against the $100
hard cap. No real-money trading path exists in the repository.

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
both 95% intervals crossing zero. A knowledge graph is therefore deferred until a simpler retriever
shows measurable incremental value.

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
