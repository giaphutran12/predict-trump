# Data source register

This register separates sources that are safe to use now from promising sources that still need
license, provenance, or timestamp checks. A large corpus is not useful if its historical cutoff
cannot be reconstructed.

The machine-readable source of truth is [`config/sources.toml`](../config/sources.toml). Its 42
rows include admitted, context-only, discovery-only, and blocked sources so that a missing policy
cannot silently become permission. Each row freezes canonical domain, access method, terms URL,
license label, allowed roles, priority, required timestamps, correction policy, rate limit, overlap
group, and notes. Text enters evidence only when both admission state and requested role allow it.

Release 2 activates only two official adapters: GovInfo CPD and Federal Register presidential
documents. APP documents and pool reports, Twitter, Truth Social, and every later family remain
uncollected in this release even when listed for future review. Network reachability is checked only
through the explicit `sources probe` command.

## Use now

### Polymarket public events and markets

- **Role:** learn the action taxonomy, discover currently traded questions, preserve resolution
  wording, and compare paper probabilities with public market prices.
- **Sources:** [market discovery](https://docs.polymarket.com/market-data/discover-markets),
  [markets and events](https://docs.polymarket.com/concepts/markets-events), and
  [resolution](https://docs.polymarket.com/concepts/resolution).
- **Contract:** the event groups related markets; each binary question resolves independently
  unless the event is explicitly negative-risk. Resolution rules, source, deadline, and edge cases
  are authoritative. A dated deadline in the rule overrides the child market API field, which in
  turn overrides the parent event's broad end date.
- **Cutoff rule:** `observed_at` for the market snapshot must be no later than the forecast context
  cutoff. Prices or volumes captured later are future information and the slate is rejected. In
  longitudinal evaluation, a label becomes eligible only at the authoritative resolution
  artifact's `finalized_at`; neither `market_closed_at` nor the market deadline proves availability.
- **Limits:** the API corpus reflects what traders chose to list. It is a market-compatible action
  ontology, not a complete theory of presidential behavior.

### Official White House video and captions

- **Role:** current Trump monologues, event metadata, and audio for reporter-to-Trump diarization.
- **Provenance:** original White House YouTube uploads with stable video IDs and upload dates.
- **Cutoff fields:** event date from the title when present, upload date, video ID, and source URL.
- **Limits:** automatic captions do not reliably separate reporters from Trump. Use ElevenLabs
  diarization only for a bounded Q-and-A subset.

### Official 2017-2021 White House archive

- **Role:** historical human-edited, speaker-labeled reporter-to-Trump exchanges.
- **Cutoff fields:** exact page date when available; otherwise the official monthly sitemap bucket.
- **Leakage control:** all pages from one month stay on the same side of a chronological split.
- **Limits:** the archive ends in 2021, so it supplies behavioral coverage but cannot be the final
  current-era test.

### GovInfo Compilation of Presidential Documents

- **Role:** authoritative speeches, exchanges with reporters, interviews, news conferences, and
  event metadata from 1993 onward.
- **Why it ranks first for the next collector:** the collection is official, regularly updated,
  chronological, and includes date, name, subject, location, category, and notes metadata. GovInfo
  says recent documents are checked against audio or video when available.
- **Source:** <https://www.govinfo.gov/help/cpd>
- **Implementation rule:** preserve package ID, document ID, issue date, first-seen timestamp, and
  source URL. Never replace an old snapshot silently when GovInfo corrects a document.

### Federal Register presidential documents

- **Role:** highest-value official-action source for executive orders, memoranda, proclamations,
  and determinations.
- **Source:** <https://www.federalregister.gov/developers/documentation/api/v1>
- **Cutoff fields:** signing date when supplied, publication date, public-availability evidence,
  and project ingestion time.
- **Implementation rule:** the document number is the source-native logical ID. Corrected content
  appends a version rather than rewriting an earlier artifact.

### CNN/Stiles Truth Social archive

- **Role:** Trump's own posts and reply context.
- **Why it is useful:** the linked CNN data exports JSON, CSV, and Parquet snapshots and reports a
  five-minute refresh cycle.
- **Source:** <https://github.com/stiles/trump-truth-social-archive>
- **Limits:** the repository's original workflow was disabled in October 2025. The live CNN export
  is a separate upstream source. Snapshot immutable content and `first_seen_at`; do not use mutable
  engagement totals as historical features.

## Context feeds, not response labels

### Stanford self-report grounded agents

- **Role:** methodological precedent for a full person-specific context packet and held-out
  behavioral evaluation without requiring a separate fine-tune for every person.
- **Sources:** [current paper](https://arxiv.org/abs/2411.10109),
  [Stanford overview](https://hai.stanford.edu/policy/simulating-human-behavior-with-ai-agents),
  and [generative agents repository](https://github.com/StanfordHCI/genagents).
- **Limits:** reported percentages are normalized against a participant's own retest consistency
  on surveys, personality scales, economic games, and experiments. They do not measure future
  geopolitical action accuracy and are not imported as a performance claim here.

### GDELT

- **Role:** recent people, organizations, locations, and events that may shape the next answer.
- **Source:** <https://www.gdeltproject.org/data.html>
- **Cutoff rule:** use GDELT's ingestion timestamp as the earliest availability boundary. Event time
  alone is insufficient because older events can be ingested later.
- **Limits:** noisy machine extraction. Retrieve it as context and measure lift; do not treat it as
  a fact table or direct Trump-response label.

### Wikidata

- **Role:** stable identity and office relationships such as aliases, organizations, and roles.
- **Source:** <https://www.wikidata.org/wiki/Wikidata:Database_download>
- **Cutoff rule:** weekly dumps are suitable for present-day identity resolution. Historical
  evaluation requires revision timestamps or time-qualified claims.

## Promising but gated

- **Factbase transcript mirrors:** useful current speaker-labeled coverage, but licensing and exact
  update provenance must be verified before bulk training.
- **Hugging Face Trump speech and Truth Social datasets:** useful as discovery indexes or frozen
  comparison corpora. Several carry noncommercial, no-derivatives, gated, or custom licenses.
- **Rev transcripts:** useful for held-out spot checks and gap detection, not bulk training until
  reuse terms are clear.
- **Third-party Trump archives:** use to find missing original sources, not as the canonical copy.

For any dataset supplied later, require the license, original source URLs, speaker labels, event
time, first-publication time, correction policy, and the last five refresh timestamps before it is
admitted to training.

## Temporal retrieval experiment

The project established retrieval lift in this order:

1. Fine-tuned model with no retrieval.
2. Cutoff-filtered BM25 retrieval.
3. BM25 plus dense retrieval and reranking.
4. Hybrid retrieval plus one-hop temporal adjacency.

The admitted v1 graph is deliberately narrower than that design space. It contains entity nodes
and public-exchange evidence nodes. Its only relations are `asked_about` and
`responded_with_entity`. Every edge stores event time, publication time, source URL, confidence,
and extraction version. Evidence unavailable at the simulated prediction cutoff is excluded even
if it is known today. Richer relations such as `met_with` or `holds_role` require a separate dated
source before they may enter the graph.

Keep the graph layer only if a frozen ablation shows either at least 5 percentage points of
entity recall at 20 improvement or at least 0.005 lower mention-market Brier score, with no
calibration regression. Otherwise, the simpler hybrid retriever wins.

The first admitted graph passed the entity gate on the frozen 200-case exam. Among 42 examples
whose real answer introduced a graph-known entity absent from the prompt, BM25 macro recall at 20
was 0.4643 and graph retrieval was 0.6341, a 0.1698 lift. The graph is therefore retained as an
optional context index. It has not established a prediction-market edge.
