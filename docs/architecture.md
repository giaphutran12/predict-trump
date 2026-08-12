# Behavioral next-utterance model

## Objective

Given only information available at a cutoff time, predict Donald Trump's next utterance as
accurately as possible for the situation. Prediction-market mention probabilities are derived
from this model; they are not the model's primary training target.

## System shape

1. **Chronological speech corpus**
   - Official White House YouTube videos are the first source.
   - The official 2017-2021 White House archive supplies human-edited, speaker-labeled Q-and-A.
   - Public original-language captions are preferred because they are free and timestamped.
   - ElevenLabs Scribe v2 is a fallback for missing captions or multi-speaker material where
     diarization matters. It is never called automatically merely to increase dataset size.
2. **Training examples**
   - Input: event type, location, audience, timestamp, previous Trump utterances, immediately
     preceding dialogue, and recent retrieved context available before the cutoff.
   - Output: Trump's next utterance or bounded continuation.
   - Examples are ordered and split by event date. No excerpt from one event crosses the split.
   - A second-source Q-and-A item at or after the frozen cutoff is exported to a separate
     auxiliary evaluation file. It cannot move the primary cutoff or enter training.
3. **Situational retrieval**
   - At prediction time, retrieve recent speeches, public schedule, official releases, posts,
     and current reporting published before the cutoff.
   - Every retrieved item carries a source URL and publication timestamp.
   - The first ablation is cutoff-filtered BM25 over earlier dialogue and immutable Truth Social
     posts. Dense retrieval and graph adjacency are admitted only if they beat this frozen rung.
   - The admitted graph remains a bipartite evidence index: dated public exchanges connect to
     people and entities through `asked_about` and `responded_with_entity`. One-hop traversal may
     find earlier exchanges through shared entities, but co-occurrence never becomes a friendship,
     influence, or private-knowledge claim.
4. **Generation and market projection**
   - Sample many plausible next utterances from the tuned model.
   - Apply the exact market resolution rule to every sample.
   - The fraction satisfying the rule is the model probability.
   - Report a binomial uncertainty interval. A paper edge is not actionable when the interval is
     too wide or the exact resolution wording cannot be represented by the phrase matcher.
   - Compare it with the market probability, spread, and fees in paper-trading mode.

## Evaluation ladder

The model must pass each rung before the next paid step:

1. Next-utterance holdout loss against the untuned base model.
2. Phrase and named-entity recall on future events.
3. Calibration and Brier score for held-out mention markets.
4. Incremental value over the opening market probability on identical rows.
5. Forward paper-trading results after spread and fees.

Generation comparisons use a deterministic event-balanced slice spanning the complete future
holdout. A convenient first-N slice can be dominated by a handful of long press events and is not
accepted as the final model-selection benchmark. Paired confidence intervals resample whole source
events rather than pretending adjacent questions from one appearance are independent.

Semantic similarity is diagnostic only. A continuation can sound Trump-like while predicting
the wrong topic, person, number, or decision. Model selection therefore reports both full-token
overlap and a standard English stop-word-filtered content-token score.

## Relationship memory and weights

The model weights are behavioral compression; the temporal graph is auditable working memory.
This follows the practical division in Andrej Karpathy's Software 3.0 talk: the model behaves like
the compute layer, while the context window behaves like memory. It is not evidence that Karpathy
prescribed a knowledge graph. The implementation rule here is smaller and testable: retrieve at
most three cited earlier exchanges, cap each response excerpt at 40 words, and preserve the raw
source event behind every edge. See the [YC talk transcript](https://www.ycombinator.com/library/MW-andrej-karpathy-software-is-changing-again).

The graph-conditioned training curriculum keeps every original example and interleaves at most
4,000 extra entity-bearing examples. Each extra example reconstructs relationship memory at that
historical date. Examples without earlier evidence are skipped. A single epoch is used because the
earlier two-epoch experiment collapsed answer length.

## Leakage rules

- A source published after the prediction cutoff is forbidden.
- A speech's transcript can train later examples, never its own prediction.
- Markets from the same event stay in one split.
- Early-resolved Yes markets from unfinished parent events are excluded until the event closes.
- The evaluation prompt cannot contain outcome prices, resolution notes, or post-event summaries.

## Spending rules

- Public captions and offline baselines first.
- Use Scribe only on a measured caption-quality or diarization failure set.
- First Fireworks experiment uses the smallest tunable model that can establish learning signal.
- The frozen future holdout is uploaded as a separate evaluation dataset; it is never carved from
  the training set by the provider.
- Estimate the job before launch and refuse it above the first-job cap in `config/budget.json`.
- Dedicated inference runs only for a bounded evaluation window and is deleted immediately.
