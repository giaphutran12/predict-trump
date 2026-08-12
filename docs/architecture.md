# Adaptive-horizon next-action forecaster

## Longitudinal evidence v1, Releases 1 and 2

The current implementation proves the official-source path before adding broader sources or model
complexity:

1. The frozen evaluation constitution discovers every active market through deterministic
   pagination, classifies it once at first observation, and binds condition, logical proposition,
   and target-version identities. Ranked Polymarket search is not a sampling frame.
2. Target definitions, market snapshots, and authoritative outcomes are isolated artifacts. A
   label becomes trainable only at the resolution source's `finalized_at`, never merely at a market
   close timestamp.
3. GovInfo CPD and Federal Register presidential documents normalize into Evidence v2 with valid
   time, system time, immutable content hashes, and conservative forward-only fallback when exact
   historical availability cannot be proved.
4. Sorted JSONL and immutable manifests are authoritative. SQLite is rebuilt from the pinned
   manifest and must reproduce the same bitemporal query hashes.
5. BM25 document frequency and average length are computed from the exact cutoff-eligible manifest.
   Target-aware filters remove resolution evidence and post-decision summaries before ranking.
6. The frozen sparse ablation uses the same targets, training rows, finalized labels, vocabulary
   contract, and hyperparameters in both arms. Retrieval is the sole difference. Shadow collection
   is non-scored; paid inference, scored enrollment, episodes, profiles, and trading remain closed.

## Objective

Given only information available at a cutoff time, predict Donald Trump's next meaningful action
at the horizon justified by the situation. A meaningful action is one that can be written as an
objective Polymarket-style resolution question. Literal next replies, speeches, posts, and
relationship history are supporting signals.

## System shape

1. **Market-derived action ontology**
   - Discover public Polymarket questions containing Trump, then keep only actions controlled by
     Trump. Outcomes such as winning an election and actions by another person are rejected.
   - Classify accepted questions into social post, speech content, military/security, diplomacy,
     personnel/clemency, executive policy, announcement, campaign/political, legal/financial,
     public appearance, and commercial/media families.
   - Speech-word and post-count markets remain useful behavioral labels, but they are excluded
     from the next-major-action slate.
2. **Adaptive forecast horizon**
   - Use the market's explicit deadline when one exists.
   - Otherwise use a scheduled event or recent high-urgency evidence to choose 4 hours, 24 hours,
     7 days, 14 days, or 30 days.
   - A horizon controls when a prediction is made and scored. It is not used as a probability
     feature until it beats the family-only baseline on a future split.
3. **Independent action slate**
   - Deduplicate open markets into at most six actions per horizon.
   - Forecast every listed market independently because several actions can occur in one horizon.
     Rank the candidates by probability. Add `no_major_action` as a separate residual estimate.
   - The residual means none of the listed actions occurs in the horizon. It does not mean Trump
     takes no other meaningful action.
   - Changing the cutoff, horizon, or candidates changes the slate ID. Prompt version and SHA-256
     bind the probability contract, so old predictions cannot silently attach to a new question.
   - Every market row needs an `observed_at` timestamp no later than the context cutoff. A dated
     deadline in the authoritative rule takes precedence, then the child market deadline, then the
     broader parent-event deadline.
4. **Context-first specialist ensemble**
   - Six roles receive the same frozen slate: behavioral memory, speech/social, executive policy,
     diplomacy/security, political/legal, and market calibration.
   - Non-market specialists do not see market prices. The calibration specialist does.
   - Evidence includes timestamped current events, recent Trump posts, and earlier cited public
     exchanges from the temporal relationship graph.
   - Every specialist returns an independent probability for every candidate, a probability that
     none occurs, and cited evidence IDs. Candidate probabilities are not normalized to sum to one.
     Unknown citations and expert-identity drift are logged and downweighted.
5. **Chronological speech corpus**
   - Official White House YouTube videos are the first source.
   - The official 2017-2021 White House archive supplies human-edited, speaker-labeled Q-and-A.
   - Public original-language captions are preferred because they are free and timestamped.
   - ElevenLabs Scribe v2 is a fallback for missing captions or multi-speaker material where
     diarization matters. It is never called automatically merely to increase dataset size.
6. **Training examples**
   - Input: event type, location, audience, timestamp, previous Trump utterances, immediately
     preceding dialogue, and recent retrieved context available before the cutoff.
   - Output: Trump's next utterance or bounded continuation.
   - Examples are ordered and split by event date. No excerpt from one event crosses the split.
   - A second-source Q-and-A item at or after the frozen cutoff is exported to a separate
     auxiliary evaluation file. It cannot move the primary cutoff or enter training.
7. **Situational retrieval**
   - At prediction time, retrieve recent speeches, public schedule, official releases, posts,
     and current reporting published before the cutoff.
   - Every retrieved item carries a source URL and publication timestamp.
   - The first ablation is cutoff-filtered BM25 over earlier dialogue and immutable Truth Social
     posts. Dense retrieval and graph adjacency are admitted only if they beat this frozen rung.
   - The admitted graph remains a bipartite evidence index: dated public exchanges connect to
     people and entities through `asked_about` and `responded_with_entity`. One-hop traversal may
     find earlier exchanges through shared entities, but co-occurrence never becomes a friendship,
     influence, or private-knowledge claim.
8. **Generation and market projection**
   - Sample many plausible next utterances from the tuned model.
   - Apply the exact market resolution rule to every sample.
   - The fraction satisfying the rule is the model probability.
   - Report a binomial uncertainty interval. A paper edge is not actionable when the interval is
     too wide or the exact resolution wording cannot be represented by the phrase matcher.
   - Compare it with the market probability, spread, and fees in paper-trading mode.

## Evaluation ladder

The system must pass each rung before a paid expansion:

1. Major-action-family Brier score against cutoff-safe climatology on later whole events. The old
   `trump-action-baseline-v2` regression used `market_closed_at`; it remains audit-only and cannot
   promote the longitudinal system. New evidence-v1 forecasts admit a historical label only after
   the authoritative resolution artifact's `finalized_at`, with the same target cutoff applied to
   both ablation arms. Speech and post markets may be analyzed separately but cannot promote the
   major-action system.
2. Any proposed horizon probability feature against both cutoff-safe action family and
   cutoff-safe climatology on the identical contracts and history window.
3. Complete independent candidate forecasts with valid evidence citations.
4. Forward Brier and log loss after the frozen action slate resolves.
5. Incremental value over the market probability on identical questions.
6. Paper-trading results after spread and fees.

Generation comparisons use a deterministic event-balanced slice spanning the complete future
holdout. A convenient first-N slice can be dominated by a handful of long press events and is not
accepted as the final model-selection benchmark. Paired confidence intervals resample whole source
events rather than pretending adjacent questions from one appearance are independent.

Semantic similarity is diagnostic only. A continuation can sound Trump-like while predicting
the wrong topic, person, number, or decision. Model selection therefore reports both full-token
overlap and a standard English stop-word-filtered content-token score.

## Why context-first, not another blind fine-tune

The Stanford self-report agent study supports supplying rich, person-specific evidence at
inference time. Its current paper reports 83% of participant test-retest consistency from
interviews alone and 86% when interview and survey evidence are combined. That is performance on
held-out survey, personality, game, and experiment responses. It is not 86% accuracy on arbitrary
future actions. This project adopts the evidence-packet and held-out-evaluation method, not the
headline as a forecasting claim. See the [current paper](https://arxiv.org/abs/2411.10109) and
[Stanford overview](https://hai.stanford.edu/policy/simulating-human-behavior-with-ai-agents).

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
- A market snapshot, action slate, expert prediction, and eventual outcome keep separate
  timestamps. Later prices and outcomes cannot enter an earlier prompt.
- A post-cutoff or untimestamped market snapshot is rejected. An expert response without the exact
  prompt hash is rejected. Audit-only legacy overrides mark the result invalid rather than usable.
- A speech's transcript can train later examples, never its own prediction.
- Markets from the same event stay in one split.
- Early-resolved Yes markets from unfinished parent events are excluded until the event closes.
- The evaluation prompt cannot contain outcome prices, resolution notes, or post-event summaries.

## Spending rules

- Public captions and offline baselines first.
- Collect and score free public action-market history before a paid specialist call.
- Use Scribe only on a measured caption-quality or diarization failure set.
- First Fireworks experiment uses the smallest tunable model that can establish learning signal.
- The frozen future holdout is uploaded as a separate evaluation dataset; it is never carved from
  the training set by the provider.
- Estimate the job before launch and refuse it above the first-job cap in `config/budget.json`.
- Dedicated inference runs only for a bounded evaluation window and is deleted immediately.
