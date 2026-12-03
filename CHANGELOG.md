# Changelog

All notable changes to the EverAlgo monorepo are documented here. Format follows
[Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/). Each distribution follows its
own [Semantic Versioning 2.0](https://semver.org/spec/v2.0.0.html) cadence — there is no umbrella
version.

Per-distribution changelogs are the source of truth. This file is a navigation index.

## Distribution status

The table tracks the current version declared in each `packages/everalgo-*/pyproject.toml`. All eight distributions are published to PyPI.

| Distribution | Version | Changelog |
|---|---|---|
| `everalgo-core` | 0.7.0 | [packages/everalgo-core/CHANGELOG.md](packages/everalgo-core/CHANGELOG.md) |
| `everalgo-boundary` | 0.5.0 | [packages/everalgo-boundary/CHANGELOG.md](packages/everalgo-boundary/CHANGELOG.md) |
| `everalgo-clustering` | 0.3.0 | [packages/everalgo-clustering/CHANGELOG.md](packages/everalgo-clustering/CHANGELOG.md) |
| `everalgo-rank` | 0.5.0 | [packages/everalgo-rank/CHANGELOG.md](packages/everalgo-rank/CHANGELOG.md) |
| `everalgo-user-memory` | 0.11.0 | [packages/everalgo-user-memory/CHANGELOG.md](packages/everalgo-user-memory/CHANGELOG.md) |
| `everalgo-agent-memory` | 0.6.0 | [packages/everalgo-agent-memory/CHANGELOG.md](packages/everalgo-agent-memory/CHANGELOG.md) |
| `everalgo-parser` | 0.3.0 | [packages/everalgo-parser/CHANGELOG.md](packages/everalgo-parser/CHANGELOG.md) |
| `everalgo-knowledge` | 0.3.0 | [packages/everalgo-knowledge/CHANGELOG.md](packages/everalgo-knowledge/CHANGELOG.md) |

## [everalgo-user-memory/0.11.0] - 2026-12-03

Promotes 0.11.0rc1 unchanged, so Profile item source tracking (`source_ids`, `drop_deleted_sources`, `infer_sources`) is in a final release; nothing changed since the release candidate. Detail in [packages/everalgo-user-memory/CHANGELOG.md](packages/everalgo-user-memory/CHANGELOG.md).

## [everalgo-user-memory/0.11.0rc1] - 2026-12-03

`ProfileExtractor` can record which Episodes each Profile item came from, so a host that deletes an Episode can clean a stored profile without replaying the owner's history: `drop_deleted_sources` removes items whose sources were all deleted and marks the rest, with no model call, and `infer_sources` gives items stored before the host passed ids approximate sources from dates. Opt-in through the Episode extra field `source_id`; without it the model messages and the result are unchanged. No dependency change. Detail in [packages/everalgo-user-memory/CHANGELOG.md](packages/everalgo-user-memory/CHANGELOG.md).

## [everalgo-user-memory/0.10.1] - 2026-11-20

Promotes 0.10.1rc1 unchanged, so the `LanguageDetector` prompt fix is in a final release; no API or dependency change. Detail in [packages/everalgo-user-memory/CHANGELOG.md](packages/everalgo-user-memory/CHANGELOG.md).

## [everalgo-user-memory/0.10.1rc1] - 2026-11-20

`LanguageDetector` no longer lets a few words of another language decide a conversation's language: English conversations carrying a Chinese address, company, landmark or phrase were named Chinese. Prompt change only (a general rule and one worked example); no API or dependency change. Detail in [packages/everalgo-user-memory/CHANGELOG.md](packages/everalgo-user-memory/CHANGELOG.md).

## [everalgo-user-memory/0.10.0] - 2026-11-19

Promotes 0.10.0rc1 unchanged, so `LanguageDetector` is in a final release; dependency floors were already final. Detail in [packages/everalgo-user-memory/CHANGELOG.md](packages/everalgo-user-memory/CHANGELOG.md).

## [everalgo-user-memory/0.10.0rc1] - 2026-11-19

Adds `LanguageDetector`, which names the primary language of a window of conversation in one short model call so a host can pass it to the extractors as `output_language`: Chinese, Japanese or English, and English for any other language; a window with no chat text returns `None` without a call. New public API only: no existing operator changes and no dependency floor changes. Detail in [packages/everalgo-user-memory/CHANGELOG.md](packages/everalgo-user-memory/CHANGELOG.md).

## Coordinated release — 2026-11-13 (user-memory 0.9.0, agent-memory 0.6.0, rank 0.5.0, clustering 0.3.0, parser 0.3.0, knowledge 0.3.0)

The six distributions still in release candidate leave it with no code change, so every distribution of the 2026-11 contract line is now a final release. Each one's dependency floors on its siblings now name final releases, so a resolver no longer picks a release candidate for them.

| Distribution | Version | Bump |
|---|---|---|
| `everalgo-user-memory` | 0.9.0 | 0.9.0rc8 promoted unchanged; floors core `>=0.7.0`, boundary `>=0.5.0` |
| `everalgo-agent-memory` | 0.6.0 | 0.6.0rc4 promoted unchanged; floors core `>=0.7.0`, boundary `>=0.5.0`, clustering `>=0.3.0` |
| `everalgo-rank` | 0.5.0 | 0.5.0rc5 promoted unchanged; floor core `>=0.7.0` |
| `everalgo-clustering` | 0.3.0 | 0.3.0rc2 promoted unchanged; floor core `>=0.6.0` |
| `everalgo-parser` | 0.3.0 | 0.3.0rc2 promoted unchanged; floor core `>=0.6.0` |
| `everalgo-knowledge` | 0.3.0 | 0.3.0rc2 promoted unchanged; floors core `>=0.6.0`, parser `>=0.3.0` |

Detail in each package's CHANGELOG.

## Coordinated release — 2026-11-13 (core 0.7.0, boundary 0.5.0)

Two distributions leave release candidate: `everalgo-core` 0.7.0rc1 becomes 0.7.0 unchanged, and `everalgo-boundary` becomes 0.5.0. Boundary's reply is shorter on both paths. Both role sentences ask whether a message starts a new episode, and `reasoning` is one sentence of at most 25 words, which cuts the median batch reply from 299 to 38–78 output tokens on qwen3-4b-instruct-2507. On LoCoMo the score is unchanged within noise. Boundary's core floor is raised from `>=0.7.0rc1` to the final `>=0.7.0`, so a resolver no longer picks a core release candidate for it. The other six distributions have no change and keep their versions; their core floors (`>=0.7.0rc1` for agent-memory, rank and user-memory) and boundary floors (`>=0.5.0rc1` for agent-memory and user-memory) are already met by these releases.

| Distribution | Version | Bump |
|---|---|---|
| `everalgo-core` | 0.7.0 | 0.7.0rc1 promoted unchanged |
| `everalgo-boundary` | 0.5.0 | shorter replies on both paths; core floor `>=0.7.0` |

Detail in [packages/everalgo-core/CHANGELOG.md](packages/everalgo-core/CHANGELOG.md) and [packages/everalgo-boundary/CHANGELOG.md](packages/everalgo-boundary/CHANGELOG.md).

## [everalgo-user-memory/0.9.0rc8] - 2026-11-12

Episode-path profile calls no longer stall under strict structured outputs: the INIT and UPDATE reply skeletons and worked examples now write every reply-only field in schema order, so a model no longer ends an item early and emits whitespace until `max_tokens` (about 1 call in 15 on 0.9.0rc7 with `gpt-4.1-mini`; 0 of 27 after). Prompt examples only; no API or dependency floor changes. Detail in [packages/everalgo-user-memory/CHANGELOG.md](packages/everalgo-user-memory/CHANGELOG.md).

## [everalgo-user-memory/0.9.0rc7] - 2026-11-12

Episode-path profile calls work under strict structured outputs again: in 0.9.0rc6 the INIT and UPDATE reply schemas carried untyped fields, which OpenAI refuses with a 400, so every such call failed there; the fields now declare their types while validation stays as tolerant as before, and a repository test holds every reply model's strict schema to typed values. The do-not-record list also grows up: **breaking**, an entry needs a `quote` found in the batch (INIT's entries and UPDATE's `forget` are `{"topic", "quote"}`), is dated by the narrative holding it and is stored as `{"topic", "observed_at"}` plus `except`, without `evidence`; the returned `do_not_record` is the whole list, which the host stores in place of the old one. A new UPDATE `allow` operation withdraws a matter or a part of it, and past 30 entries one extra call merges redundant ones. No dependency floor changes. Detail in [packages/everalgo-user-memory/CHANGELOG.md](packages/everalgo-user-memory/CHANGELOG.md).

## [everalgo-user-memory/0.9.0rc6] - 2026-11-12

The Episode path of the profile (`ProfileExtractor.aextract_from_episodes`) grounds every item in a quote from the batch's narratives and holds a pattern the batch does not show to be regular on a `pending` list until a later batch repeats it (`ProfileExtractor(item_checks=True)`, the default). It also keeps a `do_not_record` list of matters the person asked not to be recorded. Both lists ride on the returned profile as extras the host stores and passes back in `old_profile`. **Breaking:** an Episode-path INIT reply without `do_not_record` raises `LLMOutputError`, COMPACT / REGROUP reply with operations on indexed items, and no new `implicit_traits` item is created on either path unless the extractor is built with `new_traits=True`. Items carrying an identification or account number of 12 or more digits are dropped. No dependency floor changes. Detail in [packages/everalgo-user-memory/CHANGELOG.md](packages/everalgo-user-memory/CHANGELOG.md).

## Release candidate — 2026-11-11 (core 0.7.0rc1, boundary 0.5.0rc1, user-memory 0.9.0rc5, agent-memory 0.6.0rc4, rank 0.5.0rc5)

Five distributions move to the next release candidate together, because their changes depend on each other. Time zones: core's new `format_time` / `format_date` and `render_chat_line(message, tz=)` show prompt times in a caller-chosen `datetime.tzinfo` (UTC renders exactly as before), and boundary, user-memory, agent-memory and rank take `tz=` on every entry point that shows the model a time. **Breaking in boundary:** both `BoundaryDetector` paths, `adetect_batch` and `adetect_step(items)`, return `Cuts`, indices into the caller's own input, and `to_memcells` builds the cells; `DetectionResult` and the module-level detection functions leave the public surface. The step reply is `{"reasoning", "should_end"}`, the step hard limits return to 8,192 tokens / 50 messages, and the batch prompt is rebuilt on the step prompt's rules with a time-gap line between records. User-memory's episode prompt is the EverAlgo LoCoMo reference run's, `Episode.summary` is the content's first 200 characters, and the new `EpisodeSummarizer.asummarize_memcell` writes the model's preview from the memcell beside extraction; with no language named, output follows the input's language. Core also sends `json_schema` reply schemas without the titles and descriptions pydantic derives. Dependency floors move: boundary, user-memory, agent-memory and rank require `everalgo-core>=0.7.0rc1`, and user-memory and agent-memory require `everalgo-boundary>=0.5.0rc1`. Clustering, knowledge and parser have no change and keep their versions; core 0.7.0rc1 meets their core floors, and none of them uses the newly deprecated `format_utc_time` / `format_utc_date`.

| Distribution | Version | Bump |
|---|---|---|
| `everalgo-core` | 0.7.0rc1 | caller-chosen zone for prompt times; reply schemas without derived titles and descriptions; `format_utc_time` / `format_utc_date` deprecated |
| `everalgo-boundary` | 0.5.0rc1 | **breaking:** `Cuts` from both paths and `to_memcells`; two-field step reply; step limits 8,192 / 50; batch prompt on the step rules with gap lines; `tz=`; core floor `>=0.7.0rc1` |
| `everalgo-user-memory` | 0.9.0rc5 | reference-run episode prompt; `asummarize_memcell`; `tz=`; language follows the input; re-exports `Cuts`; floors core `>=0.7.0rc1`, boundary `>=0.5.0rc1` |
| `everalgo-agent-memory` | 0.6.0 | `tz=` on `AgentProfileExtractor`; re-exports `Cuts`; floors core `>=0.7.0rc1`, boundary `>=0.5.0rc1` |
| `everalgo-rank` | 0.5.0 | `tz=` on `aagentic_retrieve`; core floor `>=0.7.0rc1` |

Detail in [packages/everalgo-core/CHANGELOG.md](packages/everalgo-core/CHANGELOG.md), [packages/everalgo-boundary/CHANGELOG.md](packages/everalgo-boundary/CHANGELOG.md), [packages/everalgo-user-memory/CHANGELOG.md](packages/everalgo-user-memory/CHANGELOG.md), [packages/everalgo-agent-memory/CHANGELOG.md](packages/everalgo-agent-memory/CHANGELOG.md) and [packages/everalgo-rank/CHANGELOG.md](packages/everalgo-rank/CHANGELOG.md).

## [everalgo-boundary/0.4.2] - 2026-10-30

Promotes the episode-continuity candidate with batch reasoning requested in one sentence of at most 25 words and a shorter example explanation. **Breaking from 0.4.1:** both detection paths return `(cells, tail)` and the batch model schema omits `tail_complete`; callers own tail flushing. See the [package changelog](packages/everalgo-boundary/CHANGELOG.md) and [migration guide](packages/everalgo-boundary/README.md#migrating-from-041). Other distributions and dependency floors are unchanged.

## [everalgo-rank/0.5.0rc4] - 2026-10-30

Bounds `acluster_retrieve`'s cluster expansion. The expansion grew with cluster size rather than with any `k`, so one large cluster sent thousands of members to the caller's rerank. The new `max_members` and `member_retrieve` keep seed hits first and fill the rest of the budget with the members the caller's `member_retrieve` ranks highest; at or under the budget nothing is cut. The default (`None`) leaves behaviour unchanged. See the [package changelog](packages/everalgo-rank/CHANGELOG.md). Other distributions and dependency floors are unchanged.

## [everalgo-boundary/0.4.2rc0] - 2026-10-29

Releases the episode-continuity candidate for batch boundary detection. **Breaking:** both batch and step return only `(cells, tail)`, and the batch model schema removes `tail_complete`; callers own tail flushing. Input labels start at zero and identify new-episode starts. The step decision prompt is unchanged. See the [package changelog](packages/everalgo-boundary/CHANGELOG.md) and [migration guide](packages/everalgo-boundary/README.md#migrating-from-041). Other distributions and dependency floors are unchanged.

## [everalgo-boundary/0.4.1] - 2026-10-27

Fixes premature closure of single-message and multi-message streaming workflows by distinguishing task execution from closed status exchanges. Batch input preserves message boundaries when content contains XML delimiters or line breaks, and the prompt requests short tail evidence without changing the strict reply schema or step path. See the [package changelog](packages/everalgo-boundary/CHANGELOG.md). Other distributions and dependency floors remain unchanged.

## Release candidate — 2026-10-22 (agent-memory 0.6.0rc3)

One distribution moves to the next release candidate for one feature: optional correctness admission before agent Case extraction. `AgentCaseExtractor(gate=AgentCaseGate(judge=...))` asks a host-supplied `CaseJudge` for the probability that the work in a closed conversation was completed correctly, admits it at `>=0.70`, and admits conversations above 50,000 `o200k_base` tokens without a judge call; an admitted Case carries `case_gate` provenance that routes its Skill extraction to an admitted-case variant of the success prompt. The judge is a Protocol: the host owns the provider, transport and credentials, and algo owns the question text, sizing, thresholds and probability validation. Without a gate nothing changes. No dependency floor moves; the other seven distributions have no change and keep their versions.

| Distribution | Version | Bump |
|---|---|---|
| `everalgo-agent-memory` | 0.6.0rc3 | optional Case admission gate with a host-supplied judge |

Detail in [packages/everalgo-agent-memory/CHANGELOG.md](packages/everalgo-agent-memory/CHANGELOG.md).

## Coordinated release — 2026-10-20 (core 0.6.0, boundary 0.4.0)

Two distributions leave release candidate: `everalgo-core` 0.6.0rc3 and `everalgo-boundary` 0.4.0rc5 become 0.6.0 and 0.4.0. Core has no code change since 0.6.0rc3. Boundary's source is byte-for-byte that of 0.4.0rc5; the one change is its core floor, raised from `>=0.6.0rc3` to the final `>=0.6.0`, so a resolver no longer picks a core release candidate for it. The other six distributions have no change and keep their versions; their core floors (`>=0.6.0rc3` for clustering, knowledge, rank and user-memory, `>=0.6.0rc2` for agent-memory and parser) and the boundary floor of agent-memory and user-memory (`>=0.4.0rc1`) are already met by these releases.

| Distribution | Version | Bump |
|---|---|---|
| `everalgo-core` | 0.6.0 | 0.6.0rc3 promoted unchanged |
| `everalgo-boundary` | 0.4.0 | 0.4.0rc5 promoted unchanged; core floor `>=0.6.0` |

Detail in [packages/everalgo-core/CHANGELOG.md](packages/everalgo-core/CHANGELOG.md) and [packages/everalgo-boundary/CHANGELOG.md](packages/everalgo-boundary/CHANGELOG.md); the release-candidate sections below record the changes since 0.5.1 and 0.3.0.

## Release candidate — 2026-10-19 (boundary 0.4.0rc5)

One distribution moves to the next release candidate for one fix: the third batch worked example's `reasoning` drops a tail note the reply format does not allow, so the example matches the definition's "and nothing more". The reply contract and the `BoundaryDetector` interface are unchanged. No dependency floor moves; the other seven distributions have no change and keep their versions.

| Distribution | Version | Bump |
|---|---|---|
| `everalgo-boundary` | 0.4.0rc5 | third batch example's `reasoning` ends at its split points |

Detail in [packages/everalgo-boundary/CHANGELOG.md](packages/everalgo-boundary/CHANGELOG.md).

## Release candidate — 2026-10-19 (boundary 0.4.0rc4)

One distribution moves to the next release candidate for a batch-prompt revision: `reasoning` is bounded to short topic labels with their message ranges and the split points, the cross-day split rule and the transition-phrase line are removed, and the first worked example shows a courtesy reply staying with the topic it closes. The reply contract and the `BoundaryDetector` interface are unchanged. No dependency floor moves; the other seven distributions have no change and keep their versions.

| Distribution | Version | Bump |
|---|---|---|
| `everalgo-boundary` | 0.4.0rc4 | short-label batch `reasoning`, no cross-day or transition-phrase rule, courtesy-reply example |

Detail in [packages/everalgo-boundary/CHANGELOG.md](packages/everalgo-boundary/CHANGELOG.md).

## Release candidate — 2026-10-13 (user-memory 0.9.0rc4)

One distribution moves to the next release candidate for one fix: reflection keeps every time as the episodes wrote it. Both reflect modes used to demand a UTC label on every clock time, which contradicted episode v2.2: extraction labels only the clock times it derives itself and leaves the ones speakers quoted unlabelled, because their timezone is unknown, so merging invented a zone for exactly those times ("at 4" became "4:00 UTC"). The two time rules now add or drop no zone label. No dependency floor moves; the other seven distributions have no change and keep their rc3 or rc2 versions.

| Distribution | Version | Bump |
|---|---|---|
| `everalgo-user-memory` | 0.9.0rc4 | reflect time rules keep clock times as written, adding no UTC label |

Detail in [packages/everalgo-user-memory/CHANGELOG.md](packages/everalgo-user-memory/CHANGELOG.md).

## Coordinated release — 2026-10-13 (rc3)

Six distributions move to the next release candidate for one refactor: the `<custom_instructions>` block that closes a system message is now built in one place, `everalgo.utils.append_custom_instructions` in `everalgo-core` 0.6.0rc3. Five packages that take `custom_instructions` each kept their own copy of that logic; they call the core function instead, and a repository test fails on a copy. The rendered system message is byte-for-byte unchanged through every public entry point. One edge differs: a direct call of an `everalgo-user-memory` prompt module's `assemble_system_prompt` with an empty or blank `custom_instructions` now leaves the block out, as `None` does, where it used to emit an empty block. Because the five packages import a function that only `everalgo-core` 0.6.0rc3 defines, their core floor becomes `>=0.6.0rc3`; `everalgo-agent-memory` and `everalgo-parser` have no change and stay at `0.6.0rc2` and `0.3.0rc2`.

| Distribution | Version | Bump |
|---|---|---|
| `everalgo-core` | 0.6.0rc3 | new `everalgo.utils.append_custom_instructions` |
| `everalgo-boundary` | 0.4.0rc3 | calls the core function; core floor `>=0.6.0rc3` |
| `everalgo-rank` | 0.5.0rc3 | calls the core function, private `_render.py` removed; core floor `>=0.6.0rc3` |
| `everalgo-user-memory` | 0.9.0rc3 | calls the core function, private `nonblank` removed; core floor `>=0.6.0rc3` |
| `everalgo-knowledge` | 0.3.0 | calls the core function, private `_render.py` removed; core floor `>=0.6.0rc3` |
| `everalgo-clustering` | 0.3.0 | calls the core function; core floor `>=0.6.0rc3` |

Detail in each `packages/everalgo-<dist>/CHANGELOG.md`.

## Coordinated release — 2026-10-13 (rc2)

Six distributions move to `rc2` for two changes; `everalgo-knowledge` and `everalgo-clustering` are unchanged and stay at `0.3.0rc1`. First, `everalgo.utils.InvalidInputError` (a `ValueError` subclass, defined in `everalgo-core` 0.6.0rc2) is now what every operator and core tool raises for data a caller passed that does not meet a precondition, the counterpart of `LLMOutputError`: a host reads it as terminal by type (fix the data or the call, do not retry) instead of guessing from a bare `ValueError`, and existing `except ValueError` handlers keep working. Second, `everalgo-user-memory` 0.9.0rc2 adds `EpisodeSummarizer`, which writes the display preview of an episode text already stored, from the same one-place summary description the extractor's prompt uses. Because the packages below now raise or import a class that only `everalgo-core` 0.6.0rc2 defines, their core floor becomes `>=0.6.0rc2`; the other floors do not move.

| Distribution | Version | Bump |
|---|---|---|
| `everalgo-core` | 0.6.0rc2 | `InvalidInputError`; `render_chat_line`, `format_utc_date` and `fetch_uri` raise it |
| `everalgo-boundary` | 0.4.0rc2 | raises `InvalidInputError` for a message with no timestamp; core floor `>=0.6.0rc2` |
| `everalgo-rank` | 0.5.0rc2 | raises `InvalidInputError` for the missing `llm`, an unsupported `fusion_mode` and an empty candidate; core floor `>=0.6.0rc2` |
| `everalgo-user-memory` | 0.9.0rc2 | raises `InvalidInputError` for every caller precondition; new `EpisodeSummarizer` and `EPISODE_SUMMARY_FIELD_RULE`; core floor `>=0.6.0rc2` |
| `everalgo-agent-memory` | 0.6.0rc2 | raises `InvalidInputError` for a message with no timestamp; core floor `>=0.6.0rc2` |
| `everalgo-parser` | 0.3.0 | raises `InvalidInputError` for an unusable `RawFile` or uri, and quotes a uri without its query, fragment or credentials; core floor `>=0.6.0rc2` |

Detail in each `packages/everalgo-<dist>/CHANGELOG.md`.

## Coordinated release — 2026-10-13 (rc1)

All eight distributions move to one LLM contract at once, so a host upgrades them together. `everalgo-core` 0.6.0rc1 defines it: an operator passes the pydantic model it will validate the reply against as `response_format`, calls `LLMClient.achat`, gets the reply back as `str`, and validates it with `everalgo.llm.parse_reply`; a reply that does not validate raises `everalgo.llm.LLMOutputError`, with no repair and no retry. Every operator also sends a static system message of rules and a user message holding only the data, and every time a prompt shows a model is `YYYY-MM-DD HH:MM UTC`. Every package that depends on `everalgo-core` raises its floor to `>=0.6.0rc1`, `everalgo-user-memory` and `everalgo-agent-memory` require `everalgo-boundary>=0.4.0rc1`, `everalgo-agent-memory` requires `everalgo-clustering>=0.3.0rc1`, and `everalgo-knowledge` requires `everalgo-parser>=0.3.0rc1`; the floors name `rc1` because a PEP 440 specifier such as `>=0.6.0` does not match `0.6.0rc1`, so the release candidates would not resolve against each other. All eight ship first as `rc1`, which a host installs with `--pre` or an exact pin. Pre-1.0, so every breaking change takes a minor bump (Invariant 6 of `docs/releasing.md`).

| Distribution | Version | Bump |
|---|---|---|
| `everalgo-core` | 0.6.0rc1 | minor — the `LLMClient` contract, the reference client over `httpx`, `everalgo.utils`, typed profile items |
| `everalgo-boundary` | 0.4.0rc1 | minor — one `BoundaryDetector`, strict replies, `tail_complete` replaces `should_wait`; `prompt=` removed, `custom_instructions=` appends a block to the bundled rules |
| `everalgo-clustering` | 0.3.0rc1 | minor — `acluster_by_llm`, strict reply, system / user split; `prompt=` removed, `custom_instructions=` appends a block to the bundled rules |
| `everalgo-rank` | 0.5.0rc1 | minor — strict replies for sufficiency, query generation and rerank, system / user split; the prompt overrides are removed, `custom_instructions=` appends a block to the bundled rules |
| `everalgo-user-memory` | 0.9.0rc1 | minor — first release since the 0.8.0 candidates; strict replies, `custom_instructions=` replaces `prompt=`, rewritten Episode and profile prompts |
| `everalgo-agent-memory` | 0.6.0rc1 | minor — strict replies, `AgentBoundaryDetector` removed, per-call prompt overrides removed |
| `everalgo-parser` | 0.3.0rc1 | minor — `{"text": ...}` reply contract, `model` / `finish_reason` leave `ParsedContent.metadata` |
| `everalgo-knowledge` | 0.3.0rc1 | minor — strict replies, no more silent degradation on an unparsable reply; `prompt=` removed, `custom_instructions=` appends a block to the bundled rules |

Detail in each `packages/everalgo-<dist>/CHANGELOG.md`; `docs/concepts/llm-contract.md` states the contract.

## Patch release — 2026-09-16

Three distributions updated together because trajectory truncation and knowledge splitting both consume the shared core tokenizer. Text that quotes an `o200k_base` control-token literal such as `<|endoftext|>` is now measured and sliced as ordinary text instead of raising `ValueError`. The two downstream packages require `everalgo-core>=0.5.1`, so a clean resolver cannot select an older core that lacks the helper or retains the crash.

| Distribution | Version | Bump |
|---|---|---|
| `everalgo-core` | 0.5.1 | patch — special-token-safe shared encoding for token counting and splitting |
| `everalgo-agent-memory` | 0.5.1 | patch — special-token-safe trajectory truncation and corrected core floor |
| `everalgo-knowledge` | 0.2.1 | patch — special-token-safe block splitting, corrected core floor, and removal of the redundant direct `tiktoken` dependency |

Detail in [packages/everalgo-core/CHANGELOG.md](packages/everalgo-core/CHANGELOG.md), [packages/everalgo-agent-memory/CHANGELOG.md](packages/everalgo-agent-memory/CHANGELOG.md), and [packages/everalgo-knowledge/CHANGELOG.md](packages/everalgo-knowledge/CHANGELOG.md).

## [everalgo-knowledge/0.2.0] - 2026-09-15

`parse_llm_json` no longer throws away a response whose only defect is an unescaped backslash. A model copying LaTeX out of the source document writes `$\kappa$` as `\k`, which JSON does not accept, so a complete and well-formed topic tree was discarded and the document ingested as empty — reproducibly, on every model tried. The parser now retries once with those backslashes doubled, and only after a strict parse has already failed, so valid JSON is never rewritten. LaTeX that collides with a legal escape (`\theta` / `\frac` / `\bar` are tab / form-feed / backspace) stays lossy; recovering those needs the model to emit valid JSON in the first place.

Detail in [packages/everalgo-knowledge/CHANGELOG.md](packages/everalgo-knowledge/CHANGELOG.md).

## [everalgo-knowledge/0.2.0rc1] - 2026-09-14

Knowledge extraction now caps a single atom at 20,000 tokens before assembling 80,000-token LLM batches. Oversized Markdown tables and lists split on line boundaries, table headers repeat across pieces, and block ids remain dense so downstream topic references preserve their positional contract. This release candidate fixes the production failure where a table-heavy document collapsed into one 270,000-token request; ordinary documents below the cap retain byte-identical atomization.

Detail in [packages/everalgo-knowledge/CHANGELOG.md](packages/everalgo-knowledge/CHANGELOG.md).

## [everalgo-user-memory/0.8.0rc9] - 2026-09-14

The UPDATE historical pass gets a rule of its own. Rule 4 already stopped an older narrative from rewriting newer state, and the code discards operations that try — but it still permitted adding "a fact not yet on file", which let a backfilled narrative reintroduce a superseded value as a sibling of the current one (a March narrative saying Beijing landing next to a stored Hangzhou established in August). The historical pass knows every narrative in it predates the stored profile, so it now withdraws that permission for dimensions that already hold a value; only dimensions with no value yet are added, and existing items may still gain evidence. The current pass is unaffected. **This RC's benefit is model-dependent** — measured as an improvement on `glm-5.3-flash` and a regression on `gemini-3.1-flash-lite`, so a consumer pinning it should move to the former in the same change.

Detail in [packages/everalgo-user-memory/CHANGELOG.md](packages/everalgo-user-memory/CHANGELOG.md).

## [everalgo-user-memory/0.8.0rc8] - 2026-09-08

Profile extraction from Episodes becomes time-aware. **Breaking:** `ProfileExtractor.aextract_from_episode_texts(Sequence[str], *, timestamp)` is replaced by `aextract_from_episodes(Sequence[Episode])`, so every narrative keeps its own observation date. Each profile item now carries `observed_at`, `Profile.timestamp` never moves backwards, and an Episode observed before an item was established can add facts and evidence but can no longer rewrite or delete that item — enforced in code, not only in the prompt. Callers pass only the Episodes new to the profile; a batch that straddles the stored timestamp runs as a historical pass followed by a current pass. Motivated by an EverOS backfill in which older Episodes delivered after newer ones overwrote the newer state.

Detail in [packages/everalgo-user-memory/CHANGELOG.md](packages/everalgo-user-memory/CHANGELOG.md).

## [everalgo-user-memory/0.8.0rc7] - 2026-09-04

Generic Episode generation now includes both English and Chinese worked examples. The Chinese example uses Chinese sentences containing English technical terms, giving automatic language selection a balanced demonstration without changing the output schema or caller contract.

Detail in [packages/everalgo-user-memory/CHANGELOG.md](packages/everalgo-user-memory/CHANGELOG.md).

## Release candidate — 2026-09-03 (user-memory 0.8.0rc6)

Generic Episode generation now makes `user_language` the first field of both its output schema and worked example. The field remains English-name metadata while `title`, `content`, and `summary` follow the selected participant language, removing the contradictory three-field contract that allowed language inference to be omitted.

Detail in [packages/everalgo-user-memory/CHANGELOG.md](packages/everalgo-user-memory/CHANGELOG.md).

## Release candidate — 2026-09-02 (user-memory 0.8.0rc5)

`ProfileExtractor.aextract_from_episode_texts` now filters Episode narratives independently before extraction: a narrative that does not reference the resolved target user is omitted from the model prompt, while a batch with no matching narrative still fails before the first LLM call. INIT and UPDATE share the filtering behavior, so one unrelated generic Episode no longer discards the usable owner-scoped narratives in the same batch.

Detail in [packages/everalgo-user-memory/CHANGELOG.md](packages/everalgo-user-memory/CHANGELOG.md).

## Release candidate — 2026-09-02 (user-memory 0.8.0rc4)

`ProfileExtractor` now accepts chronological generic or reflected Episode narrative strings and produces one
owner-scoped Profile without requiring Episode objects. The new path validates the resolved owner reference before
calling the model, carries caller-provided categories through every extraction and maintenance stage without treating
them as a closed whitelist, and gives factual fidelity and category accuracy equal top priority. This enables EverOS
to fan out one generic Episode to participant-specific copies while extracting a distinct Profile for each owner.

Detail in [packages/everalgo-user-memory/CHANGELOG.md](packages/everalgo-user-memory/CHANGELOG.md).

## Release candidate — 2026-09-01 (user-memory 0.8.0rc3)

Episode extraction now declares the participants' language before writing whenever the caller leaves
`output_language` unset, exposing a normalized `user_language` for downstream language pinning without an
extra LLM call. Episode title and relative-time guidance now focus on the core event, resolve each reference
from its containing message, and preserve vague or range-granularity expressions. Summary generation adds a
faithfulness contract, while the 400-unit guard repairs an over-wide summary from that summary alone.

Detail in [packages/everalgo-user-memory/CHANGELOG.md](packages/everalgo-user-memory/CHANGELOG.md).

## Release candidate — 2026-08-30 (user-memory 0.8.0rc2)

Observability follow-up to rc1: `EpisodeExtractor` and `ProfileExtractor` log their key branch
points with criterion values, so one extraction reads as one story in the log. The episode summary
guard's tier boundaries become visible — the tier-2 entry rate IS the production model's violation
rate, repaired-vs-truncated its repair success rate — and the profile lane logs its maintenance
routing (total-cap breach → compact, group breach → scoped regroup) with the numbers that triggered
it. Five caplog tests pin the surface. No behaviour changes; rc2 supersedes rc1 for the dev
verification round so the logs are there to read.

## Release candidate — 2026-08-29 (user-memory 0.8.0rc1)

Two production-driven changes, both verified on lifecycle/matrix experiments before shipping.

**Profile items go atomic** (breaking): one fact, one item — `category` becomes a group key that many
items share instead of a unique key whose single item absorbs its whole dimension. The fold path
(`"; "`-joining new prose into an existing item) is removed; growth moves to the item-count axis where
dedupe, caps (60 total / 8 per label / 250-unit width backstop) and the new group-scoped REGROUP pass
govern it. `implicit_traits` is redefined as grounded inference (`{trait, description, basis}`, no
`evidence` field). Verified over a 720-run lifecycle matrix: max description 123-294 chars vs baseline
564-1483, recall within pre-registered bounds, noise-round churn ≈0.

**Episode summaries get a hard width cap**: production 2026-08 had 22.1% of a month's summaries over
400 ASCII-equivalent units (max 9,038 chars — the scene's qwen3-4b finetune restated `content` as
`summary`). The extractor now enforces the cap with a three-tier guard that never raises: compliant
passes untouched → one compress call over `content` → sentence-boundary truncation with the ellipsis
replacing the final terminator. Prompt spec rewritten around compression (1-3 short sentences, bilingual
anchors); 540-run matrix across three stock models: no regression, the failure shape reproduced 0/540
on stock models — the guard, not the prompt, is the load-bearing fix.

RC note: cloud consumers pin exact versions, so `==0.8.0rc1` installs normally; the pre-release
marker keeps it out of any unpinned resolution until the final 0.8.0.

## Minor release — 2026-08-20 (user-memory)

`ProfileExtractor`'s three prompts are rewritten around one definition of what a profile is: a portrait of a
person, not a log of what happened. The reported symptom was a real profile holding 22 `explicit_info` items
with 20 of them under two category names; the cause was not label choice but that every operation in a
conversation was being restated as a standing capability — 8.0 items per run on a purely operational corpus,
86% of them claims like `负责测试执行` that the person never made. Category collision followed from those items
all being the same kind of thing.

No public API changes. What changes is what the extractor writes: an operational conversation can now
correctly yield nothing; a stated fact lands in `explicit_info` rather than being rephrased as a disposition;
no item names the subject; facts about one dimension merge into one item; transient statements are dropped.
The bump is minor rather than patch because compaction now runs at the item limit instead of 50% beyond it, so
a profile between 31 and 45 items makes one more LLM call than it used to.

Verified across five models from four vendors and three corpora (the tuned Chinese software-engineering one, a
non-technical Chinese one, and an English one): 45 must-keep checks all at 20/20, capability phrasing and
subject naming at 0.00 per run everywhere. One limitation stands and is documented in the module docstring — a
record of the work still reaches `explicit_info` at 1.4-1.8 items per run on a purely operational corpus, and
four rules written against it each regressed something else.

| Distribution | Version | Bump |
|---|---|---|
| `everalgo-user-memory` | 0.7.0 | minor — profile prompt rewrite; compaction threshold now the item limit |

Detail in [packages/everalgo-user-memory/CHANGELOG.md](packages/everalgo-user-memory/CHANGELOG.md).

## Minor release — 2026-08-19 (boundary)

Three distributions, one change. Boundary detection asks the model whether the trailing segment it could
not close is even interpretable yet — `should_wait` — and has always required the answer to be present,
rejecting a response that omits it. `detect_boundaries` then read the boundary indices and dropped that
answer on the floor, so no caller since 0.1 could see a verdict the model was computing and the library
was enforcing. It matters because a non-empty tail is the ordinary case, while `should_wait` marks the
narrower one: a trailing segment holding only a media placeholder, a bare "ok", or a system notification,
which a caller should not extract from and cannot otherwise distinguish.

`DetectionResult` therefore gains a third field, which breaks two-value unpacking — `cells, tail = ...`
now raises. Named access is unaffected. The field is `bool | None` rather than `bool`: the single-step
detection path answers a different question and never evaluates the trailing segment, so it reports
`None` instead of guessing. Inverting its `should_end` was considered and rejected — both flags default to
"no" for unrelated reasons, so the inversion would report "wait" on nearly every step and, on the steps
that do close an episode, claim "no need to wait" about a tail it never looked at.

The two consumer distributions move for the same reason and raise their `everalgo-boundary` floor to
`>=0.3.0`. Unlike the previous release, an older boundary here is a hard failure rather than something
absorbed silently: `DetectionResult` is a `NamedTuple`, and the arity mismatch raises. Per-distribution
detail in each package's CHANGELOG.

| Distribution | Version | Bump |
|---|---|---|
| `everalgo-boundary` | 0.3.0 | minor (breaking) — `DetectionResult.should_wait`; two-value unpacking removed |
| `everalgo-user-memory` | 0.6.0 | minor (breaking) — three-field `DetectionResult`; `adetect_step` reports `should_wait=None` |
| `everalgo-agent-memory` | 0.5.0 | minor (breaking) — three-field `DetectionResult`; verdict forwarded through trajectory remapping |

## Minor release — 2026-08-19 (episode summary)

Two distributions updated together, because the change spans both. `Episode.summary` was supposed to be a
short preview of an episode; nothing ever wrote one. The consumer side was ported from an opensource
extractor whose LLM contract had the field, the prompt side was not, so for every release from 0.1 through
0.4 the field was a blind `episode[:200]` slice — cut mid-word in English, and in Chinese, where 200
characters is most of an episode, a verbatim copy of the body. Callers were reading that as a summary.

The extractor and the reflector now require the model to write one, and `Episode.summary` is a declared,
required field rather than an `extra="allow"` passenger. Required is deliberate: it makes the type-checkers
name every construction site that forgets it, where a default would let the field decay back into the blank
preview being fixed. Both distributions are therefore breaking, and `everalgo-user-memory` raises its
`everalgo-core` floor to `>=0.5.0` — the guarantee it advertises is not true against an older core.

The same `everalgo-user-memory` release carries the output-language work: an `output_language` argument on
every LLM-backed operator, backed by roughly 14000 measured extractions, and the removal of the `prompts/zh/`
tree it makes redundant. Naming the language measured zero wrong-language output; leaving the model to infer
it bottoms out around 10%. Per-distribution detail in each package's CHANGELOG.

| Distribution | Version | Bump |
|---|---|---|
| `everalgo-core` | 0.5.0 | minor (breaking) — `Episode.summary` declared and required; `assert_episode_shape` checks it |
| `everalgo-user-memory` | 0.5.0 | minor (breaking) — model-written `summary` on episode + reflect; `output_language` on every operator; `prompts/zh/` removed |

## Patch release — 2026-08-04

One distribution updated. `ProfileExtractor`'s UPDATE path applied each operation to a list it was mutating as it went, so a delete shifted the index every later operation addressed — silently editing or removing the wrong profile item and returning a structurally valid profile with wrong contents that a caller could not detect, work around, or recover from. Indices now resolve against the profile snapshot the model was actually shown. The same release closes five routes to duplicate profile items, including two that no operation could reach before: the INIT path, which wrote the LLM's output through unchecked, and compaction, the very mechanism meant to collapse duplication. Because an update now deduplicates the whole bucket, a profile already polluted before this release heals on its next update. Per-distribution detail in the package CHANGELOG.

| Distribution | Version | Bump |
|---|---|---|
| `everalgo-user-memory` | 0.4.1 | patch — profile update indices resolved against the original snapshot; duplicate items removed on every write path; per-op rejection warnings |

## Minor release — 2026-07-30

Two distributions updated, independently. Every prompt in `everalgo-user-memory` now judges output language from what the conversation participants themselves write — with an operational test for what counts as pasted material — and every absolute clock time an extractor emits carries the `UTC` label in a 24-hour format; the `zh` prompt set reached parity with `en`. `everalgo-agent-memory` gains `aextract_with_reason`, which returns a typed rejection reason instead of leaving an empty result only explicable from the log. Per-distribution detail in each package's CHANGELOG.

| Distribution | Version | Bump |
|---|---|---|
| `everalgo-user-memory` | 0.4.0 | minor — participant-anchored output language; `UTC`-labelled 24-hour times; `prompts/zh/atomic_fact_from_text.py` added |
| `everalgo-agent-memory` | 0.4.0 | minor — `aextract_with_reason` + typed `CaseSkipReason` / `SkillSkipReason`; `asgiref` declared explicitly |

## Patch release — 2026-07-21

One distribution updated. Per-distribution detail in the package CHANGELOG.

| Distribution | Version | Bump |
|---|---|---|
| `everalgo-user-memory` | 0.3.2 | patch — `ProfileExtractor` scoped to `sender_id`; cross-owner leakage fix |

## Patch release — 2026-06-24

Three distributions updated. Per-distribution detail in each package's CHANGELOG.

| Distribution | Version | Bump |
|---|---|---|
| `everalgo-core` | 0.4.0 | minor — BREAKING: removed `retry_on_json_parse_failure` + `allm_judge`/`JudgeResult` |
| `everalgo-rank` | 0.4.1 | patch — internal variable rename (`member_to_cluster`) |
| `everalgo-user-memory` | 0.3.1 | patch — episode prompt timestamp anchor fix |

## Coordinated minor — 2026-06-16

Three distributions updated. `everalgo-knowledge` is published to PyPI for the first time. Per-distribution detail in each package's CHANGELOG.

| Distribution | Version | Bump |
|---|---|---|
| `everalgo-core` | 0.3.0 | minor — `CategorySpec` type + `KnowledgeMemory.category_id` field |
| `everalgo-rank` | 0.4.0 | minor — category-aware retrieval (`acategory_retrieve`) |
| `everalgo-knowledge` | 0.1.1 | **first public release** — `KnowledgeExtractor` pipeline + `aclassify_category` |

## Coordinated patch + minor — 2026-06-15

Seven distributions updated. All relicensed from MIT to Apache-2.0. Per-distribution detail in each package's CHANGELOG.

| Distribution | Version | Bump |
|---|---|---|
| `everalgo-core` | 0.2.1 | patch |
| `everalgo-boundary` | 0.2.1 | patch |
| `everalgo-clustering` | 0.2.1 | patch |
| `everalgo-rank` | 0.3.1 | patch |
| `everalgo-parser` | 0.2.1 | patch |
| `everalgo-user-memory` | 0.3.0 | minor — `EpisodeReflector` |
| `everalgo-agent-memory` | 0.3.0 | minor — `AgentProfileExtractor` + case filter |

## [everalgo-rank/0.3.0] - 2026-05-28

Per-distribution minor bump of `everalgo-rank` only. Other distributions are unchanged.

### Changed (breaking)

- `everalgo-rank`: skill ranker's standalone post-rerank verify stage is removed; relevance grading folds into a single LLM pass with a new `min_rerank_score` hard-threshold gate. Public API `averify` / `verify` and the `enable_verify` / `verify_threshold` / `verify_prompt` parameters are gone. See [packages/everalgo-rank/CHANGELOG.md](packages/everalgo-rank/CHANGELOG.md#030---2026-05-28) for migration.

### Changed

- License relicensed from MIT to Apache-2.0.

## [0.2.0] - 2026-05-27

Coordinated release-readiness baseline across the seven published distributions. Per-distribution detail lives in each package's CHANGELOG; highlights:

### Changed (breaking)

- `everalgo-clustering`: `cluster_by_geometry` is now synchronous (pure compute, no I/O).
- `everalgo-boundary` / `everalgo-user-memory`: the unimplemented `WorkspaceMemCellExtractor` stub is removed from the public API (reachable only via explicit submodule import).
- `everalgo-core`: the empty `everalgo.protocols` placeholder is removed.

### Changed

- Packaging metadata enriched across all distributions (keywords, full classifiers, author email).
- Coverage gate centralised in `pyproject.toml`; CI now tests Python 3.12 / 3.13 / 3.14; tag-triggered PyPI publish via Trusted Publishing added.
- Community health files added (`SECURITY.md`, `CODE_OF_CONDUCT.md`, `CONTRIBUTING.md`, `CITATION.cff`).
- `everalgo-knowledge` marked not-for-publish (`Private :: Do Not Upload`); namespace reserved only.

## [0.1.0] - 2026-05-17

### Added

- **Monorepo scaffold** — 8-distribution uv virtual workspace with a shared lockfile and PEP 420 native namespace packages under `everalgo.*`.
- **Release infrastructure** — `cliff.toml` for per-distribution CHANGELOG generation, `py.typed` markers, pre-commit hook (`ruff check --fix` + `ruff format` + standard sanitisers).
- **Logging conventions (ADR-013)** — `NullHandler` on every subpackage logger; `SensitiveHeadersFilter` on the `everalgo.llm` logger; ruff rules `G` + `LOG` + `TRY` enforce library-safe logging patterns.
- **6 runnable quickstart examples** under `examples/` covering boundary detection, geometry clustering, Episode extraction, AgentCase extraction, rerank, and the full user-memory pipeline. All use `FakeLLMClient`; no API key required.
- **Cross-package integration tests** under `tests/integration/` for the full user-memory pipeline and full agent-memory pipeline.
- **`Cluster.members: list[str]`** — caller-supplied entity ids; algorithm appends on merge, never inspects semantics. Caller uses this to track which business entities belong to each cluster.
- **`EpisodeExtractor` generic mode** — pass `sender_id=None` to extract one whole-memcell generic episode using `EPISODE_GENERATION_PROMPT` (cheaper than per-user fan-out). Pass a user id to use the USER-focused `USER_EPISODE_GENERATION_PROMPT`.
- **`AtomicFactExtractor` generic mode** — pass `sender_id=None` to extract facts not bound to any user.
- **`ProfileExtractor` UPDATE mode** — pass `old_profile=Profile` to use the incremental ops-based update path. When the merged item count exceeds an internal compact threshold, a second LLM pass runs automatically (caller-transparent). `old_profile=None` continues to trigger full INIT extraction.
- **`AgentSkillExtractor` expanded kwargs** — all policy thresholds exposed as per-call keyword arguments: `skip_quality_threshold`, `skip_maturity_scoring`, `maturity_threshold`, `retire_confidence`, `failure_quality_threshold`, `max_case_history`, `max_description_tokens`, `max_content_tokens`, `maturity_trivial_change_ratio`, `maturity_reeval_change_ratio`. `SkillConfig` public class removed; `_SkillCfg` is now an internal dataclass.
- **`skip_quality_threshold=0.2` short-circuit** in `AgentSkillExtractor` — cases with `quality_score < threshold` return `[]` without calling the LLM.
- **Time-format utilities down to core** — `format_message_timestamp` / `format_natural_language_time` live in `everalgo.llm.format` and are shared across all subpackages.
- **Robust LLM JSON parser down to core** — `everalgo.llm.parse.parse_llm_json_object` (fence → direct loads → outermost-braces fallback) shared across all subpackages.
- **Boundary prompt ISO 8601 UTC format** — all boundary detection prompts (EN and ZH) now use `YYYY-MM-DDTHH:MM:SSZ` for timestamps.
- **Instance-only LLM injection** — `llm=` is passed at constructor time only; the 4-layer global resolution (global default / scoped context / per-call override) has been removed.
- **`AgentBoundaryDetector`** — filter → detect → remap pipeline for mixed `ConversationItem` trajectories; tool-call items are preserved in output `MemCell.items`.
- **`BoundaryDetector` renamed** — `ChatBoundaryDetector` → `UserBoundaryDetector` → `BoundaryDetector` (final, matching the no-prefix convention used by all other facades).
- **Unified `MemCell` contract** — `MemCell.items: list[ConversationItem]` replaces the earlier split between text-only and tool-aware cell types.
- **Google-style docstrings** workspace-wide.

### Changed

- **Clustering API redesigned** — `cluster_by_geometry` / `cluster_by_llm` now accept `(new_cluster: Cluster, existing_clusters: list[Cluster]) → Cluster | None`; `ClusterState` removed. The caller owns `list[Cluster]`, stamps IDs, and serialises. `ClusterConfig` removed; per-function kwargs replace it.
- **`AgentSkillExtractor.aextract` signature change** — `cluster_id` parameter removed (caller stamps `AgentSkill.cluster_id` after extraction); `case_history` renamed to `supporting_cases`.
- **`AgentSkill.cluster_id`** defaults to `""` (caller stamps after extraction; algo emits empty).
- **Operator-side retry/fallback removed** — retries belong to the LLM SDK or to the caller; EverAlgo operators make exactly one LLM call and propagate errors.

### Removed

- **`Profile.sources` field** — removed from all profile prompts and the `Profile` type surface; the field was LLM-hallucinated and provided no reliable traceability.
- **`SkillConfig` public class** — replaced by per-call keyword arguments on `AgentSkillExtractor.aextract`.
- **`ClusterState`** — replaced by caller-owned `list[Cluster]`; see Changed above.
- **`ClusterConfig`** — replaced by per-function keyword arguments on `cluster_by_geometry` / `cluster_by_llm`.
- **`TextMessage` type** — merged into `ChatMessage` with multimodal `content: str | list[ContentBlock]`.
- **Dead `_conversation_item_adapter`** from `agent_memory/case.py`.

[everalgo-rank/0.3.0]: https://github.com/EverMind-AI/EverAlgo/releases/tag/everalgo-rank/v0.3.0
[0.2.0]: https://github.com/EverMind-AI/EverAlgo/releases/tag/everalgo-core/v0.2.0
[0.1.0]: https://github.com/EverMind-AI/EverAlgo/tree/everalgo-core/v0.2.0
