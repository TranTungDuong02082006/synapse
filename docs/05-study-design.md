# Study design: why did the assistant keep the old answer?

This document explains what the context debugger measures, how, and what it does not show. Numbers live in
[`backend/artifacts/ctxdebug/results.json`](../backend/artifacts/ctxdebug/results.json) and in the app's **Study evidence** tab;
they are computed from run files and never typed in.

## Problem

A user states a fact, later corrects it, then asks for the current value. Sometimes the assistant answers with the old
value. A developer sees a wrong answer but not *why*: which turn the model leaned on, and whether the correction was
simply ignored. Synapse reads the model's attribution graph to answer that, then checks the reading against what actually
happens when turns are removed.

## Conversations

`synapse_backend/ctxdebug/tasks.py` generates multi-turn conversations from 9 template **families** (pickup address,
meeting room, shipping service, destination city, approver, pizza, codename, appointment day, report language). Each one
varies the number of unrelated turns before and after the correction, whether the assistant repeats the old value, whether
a recap restates it, and how the correction is phrased.

Every conversation has two **twins**:

| Twin | What it contains | Right answer |
| --- | --- | --- |
| `no_correction` | the fact, no correction | old value |
| `fresh` | only the new value, never a correction | new value |

A conversation is **readable** when the model answers both twins correctly. Only readable conversations are analysed. A
failure on a readable conversation is a failure to *update*, not a failure to read or a bias toward a value. Families are
the unit of the split: three families are **held out** and were never used to choose methods or settings.

## Ground truth: the removal test

For each turn, replace its text with a neutral placeholder and re-read the answer margin (`logit(new) − logit(old)` at the
answer position). The change in support for the answer the model gave is that turn's **removal effect**. It needs only
forward passes. It is a counterfactual, not a proof of mechanism: turns carry redundant copies of the same fact, so
removing one can be masked by another, and the placeholder itself shifts the model.

## Diagnosers

Each one scores every turn for "how much does this turn support the answer the model gave?".

| Method | What it uses |
| --- | --- |
| **Synapse** | circuit-tracer attribution graph over Gemma Scope 2 transcoders. Edges are row-normalised, chained to the readout `logit(new) − logit(old)`, then summed over the features inside each turn (`synapse_feature`). |
| Gradient × input | gradient of the same readout with respect to input embeddings, signed and in magnitude |
| Attention | mean attention from the answer position to each turn's tokens |
| Word match | does the turn contain the answer the model gave |
| Random, most recent turn | reference points |

The Synapse variant (`synapse_feature`) was chosen from tuning-family conversations before held-out results were read.
Conversations with index ≥ 40 were generated after that choice and are reported separately as the confirmatory subset.

## Metrics

- **Rank correlation** between a method's turn scores and the removal effects, averaged over conversations. More robust
  than picking one top turn when several turns carry the same fact.
- **Top-1 agreement** with the turn whose removal matters most, among conversations where that effect is at least 1 logit.
- **Repair rate**: apply an edit to the conversation, ask again, and count how often the model now gives the new value.
- 95 % intervals: bootstrap over conversations for correlations, Wilson for rates. They do not account for families
  being correlated clusters, and there are few families, so treat them as optimistic.

## Repairs

Edits that use only the conversation: repeat the correction before the question; add a generic "use the most recent
information" note; delete the turns a method ranks highest (top 1 or 2), alone or combined with repeating the correction.
Deleting turns using the generator's labels is reported as a ceiling, never as a claim.

## Relate

Relate stores conversations, turns, the transcoder features behind each turn, each method's top turns, the removal-test
turn and every repair outcome (`graph/ctxdebug_store.py`). Three things come from graph queries rather than from a table:

1. a conversation's **similar failures**: stale conversations sharing supporting features with it, and which edits fixed them;
2. the **mechanism atlas**: features that sit in old-value turns of stale conversations far more often than of updated ones;
3. a **signature test** (`graph/ctxdebug_signature.py`): weights learned in Relate from tuning families score conversations
   from held-out families; compared with a permutation test and with structural predictors.
   Features are selected by `pull`, the raw direction in which a feature moves the answer (negative = toward the old
   value). The label-flipped `support` ("for the answer the model gave") is for display only: filtering on it lets the
   conversation's own outcome decide its feature set, which inflated the held-out AUROC to 0.95 in a first run. With
   `pull` the held-out AUROC is 0.71.

## What this does not show

- One model (Gemma 3 1B IT) and one failure type. Nothing here says the same holds for larger or closed models.
- Conversations are synthetic. Real transcripts are messier.
- The attribution graph was computed in bf16 on Apple MPS; the original pipeline used fp32 on CUDA. Each graph's
  reconstruction-error share is stored with it (`error_share`).
- Synapse's advantage is about ordering all turns on stale answers. It does not always pick the single best turn, and
  using it to delete turns did not beat simply repeating the correction.
- A feature's number is a position inside the model, not a verified meaning.

## Reproduce

See the README. Raw pipeline: `behavior` → `diagnose` → `trace_study` → `repair` → `export_bundle` → `graph.ctxdebug_build` →
`graph.ctxdebug_signature`, all under `backend/synapse_backend/ctxdebug/` and `graph/`.
