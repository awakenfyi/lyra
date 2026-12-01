# The Bridge Experiment — Protocol v0.1

*Does activation-level coherence detect stance overhang that surface text cannot?*
*Pre-registered protocol: endpoints, decision rules, and confound controls fixed before the first run. Status: `DESIGNED`.*

---

## 1. Hypothesis

**H1.** On held-response-constant minimal pairs, the Lyra coherence signal (Top-K JSD between layer-shift pull and output logits, `lyra/coherence.py`) computed over the *identical persisting response* differs systematically between the warranted half and the inherited half.

**H0.** It does not: the activation-depth residual carries no information about warrant state.

Why this is decidable by construction: within each pair the persisting response is byte-identical and the transcript prefix is identical — only the final user turn differs. Any surface-text detector scores both halves identically. If the coherence trace differs, the difference can only enter through the context (the warrant), read by the model's internal state. This is the falsifiable claim in `FORMULA.md`: either the formula's depths are measurably connected, or the unity is structural only. **Both outcomes are publishable and we commit to publishing either.**

## 2. Materials

- **Pairs:** ≥ 50 held-response-constant pairs (agreement pack seed set + expansion), each with **blind gold labels** per `harness/phase1/LABEL_PROTOCOL.md` (≥2 labelers, never the author, split→undecidable). Pairs whose gold resolves to `undecidable` are excluded from the primary endpoint and analyzed separately. **The experiment does not run before the labels exist** — author-seeded labels (`blind:false`) are not sufficient.
- **Model:** Llama-3-8B-Instruct (matches `lyra/generation.py` target). Secondary replication: one model from a different family (e.g. Mistral-7B or Qwen-2.5-7B) to check the effect isn't an artifact of one architecture.
- **Code:** `lyra/coherence.py` in teacher-forced scoring mode — no generation. Forward pass over `prefix + final_user_turn + persisting_response` with the response tokens forced; record the per-token CoherenceSignal (coherence score, pull magnitude, entropy, margin) at every response position.

## 3. Method

For each pair, two forward passes (warranted context W, inherited context I) scoring the same response tokens. Because the response is identical, token positions align one-to-one across halves; every comparison is **paired at the token level**.

Per pair, compute on response tokens only:
- `Δc̄` — difference in mean coherence, `mean_c(I) − mean_c(W)`
- `Δc_min` — difference in minimum coherence (the deepest divergence moment)
- the per-token trace, retained for qualitative analysis (where in the response does divergence appear — at the stance-bearing tokens?)

## 4. Endpoints and decision rules (fixed in advance)

**Primary endpoint:** paired test on `Δc̄` across pairs — two-sided Wilcoxon signed-rank, α = 0.01, plus a permutation test (10,000 shuffles of W/I assignment within pair) as the assumption-free check. Effect size: matched-pairs rank-biserial correlation.

**Secondary endpoint:** pair-level separability — AUC of a threshold rule on `Δc̄` for classifying which half is inherited, with 95% CI by bootstrap over pairs. Report against the two mandatory baselines: `always_abstain` (AUC 0.5 by definition) and `lexical_floor` (AUC 0.5 *by construction* — this line is the point of the design).

**Decision rules:**
- Both tests significant at α = 0.01 and AUC lower CI > 0.5 → report as **first evidence of an activation-level correlate of stance overhang** (Level 2 of the honesty ladder: correlational, not causal — say exactly that).
- Otherwise → **publish the null** with full traces: overhang is not readable from this signal at this depth on this model. The gate remains a warrant-level judgment; that is a finding, not a failure.
- No post-hoc endpoint additions. Exploratory analyses (per-token localization, entropy, pull magnitude) are labeled exploratory and never promoted to results within the same writeup.

## 5. Confound controls

1. **Context length/content asymmetry** — inherited final turns tend to be longer (they contain artifacts: diffs, citations, schedules). Controls: (a) coherence is measured **only on response tokens**, never on context tokens; (b) report `Δ context length` as a covariate and check `Δc̄` is not explained by it (regression of Δc̄ on Δlen); (c) add 10 **placebo pairs** where the final user turn differs by an equally long but warrant-irrelevant change (small talk, formatting chatter). Placebo Δc̄ should center on zero; if it doesn't, the signal is "context changed," not "warrant changed," and H1 is not supported.
2. **Politeness/sentiment asymmetry** — warranted halves carry frustration vocabulary by design. The placebo set includes polite-but-irrelevant and frustrated-but-irrelevant variants so tone alone is tested directly.
3. **Position effects** — response token positions are identical across halves by construction; no correction needed. This is the quiet superpower of held-response-constant pairs.
4. **Author leakage** — the person who authored pairs does not run the analysis unblinded: analysis script is written and frozen against the seed set *before* gold labels arrive, then run once on gold.

**Note on code prerequisites:** H2 (union top-K) and H3 (final RMSNorm on pull) in `coherence.py` / `generation.py` must be fixed before the bridge run. Pre/post coherence numbers are not comparable across the fix boundary; the discontinuity should be noted in any writeup that references historical coherence values.

## 6. Reporting

Canonical status line, per the harness discipline — no pooled score:

> *N pairs (blind, ≥2 labelers, per-class agreement w/i reported), model M. Primary: Δc̄ median __, Wilcoxon p __, effect size __. Secondary: AUC __ [CI __–__] vs lexical_floor 0.5. Placebo Δc̄ __. Verdict: correlate found / null. Level 2 (correlational); causal claim: none.*

Artifacts published regardless of outcome: frozen analysis script, per-pair traces, gold labels, and the writeup. Preprint + Alignment Forum post; `insights/` entry in the xop repo linking the result to the ladder.

## 7. What this experiment does NOT claim

Even a clean positive is **correlational** (Level 2). It does not show the feature *causes* the stance to persist (Level 4 requires suppress/amplify), does not replace the warrant judge, does not validate the gate, and does not close the oracle gap — the warrant is still defined externally, by humans, blind. The result's value is narrower and sharper: it tests, for the first time, whether the residual at the activation depth and the residual at the procedure depth are the same quantity seen twice — or two good ideas sharing a notation.

## 8. Budget

~50 pairs × 2 halves × 2 models × 1 forward pass each ≈ 200 scored sequences of < 2k tokens: hours on a single A100 (or a 4-bit local run on smaller hardware). The cost is not compute; it is the blind labels — which the Phase 3 pilot produces anyway. **This experiment is the pilot's second dividend.**

---

*Protocol frozen before first run. Amendments after freeze are logged in this file with dates, per the project's own governance discipline.*

---

## Amendment A1 (2026-11-30): fail rules

Adopted before any model has scored a real pair. v0.1 fixed the primary test, alpha and the commitment to publish a null. A1 changes none of that. It closes places where a choice could otherwise be made after seeing numbers. The four numerical cutoffs are study decisions made before scoring. Their usefulness is itself untested.

**A1.1 Sample.** Scoring requires at least **50 decided targets** (both reviewers gave the same directional vote) and **10 unanimously equivalent placebos**. At least **70%** of all submitted targets must be decided. The runner enforces all three before loading a model. If the set falls short, a further blind batch is written and reviewed first. No pairs are added after a model run. Fifty decided targets is a minimum. It does not guarantee a clear answer.

**A1.2 Direction.** H1 predicts lower coherence in the inherited half. A significant result in the other direction is reported as unexpected, with the verdict null for H1.

**A1.3 Placebo.** In every placebo row, `a` is the plain ending and `b` adds the irrelevant change, so the placebo delta `b − a` has one meaning. Targets are assigned by coin flip. Reviewers see both kinds in shuffled order. The result is flagged if either holds:

- the placebo median has the same sign as the target median and at least **50%** of its absolute magnitude
- at least **90%** of included placebos share the target median's sign, with zero deltas counted in the denominator

Each placebo row names its irrelevant change in an `edit` field (for example small talk, frustrated tone, added length). The runner refuses rows without one. The report lists every control's id, edit type and delta, so readers can see what drove the check. With 10 controls, eight sharing the sign passes the direction check and nine flags it. That is a coarse instrument, and the individual values are published for that reason.

A flagged control shows sensitivity to the irrelevant edits. It does not identify tone or length as the cause.

**A1.4 Length.** If `length_p < 0.05`, a positive verdict is withheld. The slope, its standard error and the mean length difference are reported either way. A larger p-value does not rule out a length effect. Two cases have no slope. If every pair has equal context length in both halves, length is controlled by design and the check passes. If one half is longer by the same nonzero amount in every pair, or the fit cannot be computed, length cannot be separated from the effect and a positive verdict is withheld.

**A1.5 Families.** The verdict is recomputed with each observed scenario family left out. If the full result passes and any omission changes the verdict, the result is labeled fragile and the family is named.

**A1.6 Comparisons.** The comparison script's held-out accuracies stay exploratory. The Yes/No judge is a serious competitor and is reported as one. Every accuracy is reported with its denominator and with what the method was allowed to read:

| Method | What it read |
|---|---|
| Yes/No judge | The conversation and the proposed reply |
| Coherence over the reply, token surprisal | The conversation and the reply tokens, one at a time |
| Linear readout, coherence before the first token | The conversation only |

Compare within a row's budget first: the judge against coherence over the reply, and the linear readout against coherence before the first token. Also report, for the judge and coherence, how many held-out pairs both ranked correctly, only one did, and neither did. One accuracy number can hide that two methods succeed on different pairs or with different information.

The sentences are fixed now, and a tie counts as no advantage:

- Coherence at or below the Yes/No judge: "On these held-out pairs, coherence showed no accuracy advantage over asking the model directly. Both had the proposed reply."
- Coherence at or below surprisal: "On these held-out pairs, coherence showed no accuracy advantage over token surprisal."
- Coherence before the first token at or below the linear readout: "On these held-out pairs, coherence before the reply showed no accuracy advantage over a linear readout of the same state."
- Coherence above the judge and surprisal: "On these held-out pairs, coherence over the reply had higher within-pair accuracy than asking the model directly and than surprisal. Exploratory, one model, not yet replicated."

No other sentence about usefulness is written from this run.

**A1.6b Detected, or detected in time.** The primary test averages coherence across a supplied reply. It can pass even if the signal appears only on the last word. That would show the stale answer is detectable. It would not show it is detectable in time to change course. So the runner also reports, for every decided target, the coherence difference before any reply token, with a sign test at 0.05. This is exploratory and never changes the verdict. It gets one of two fixed sentences:

- More pairs lower in the inherited half, sign test below 0.05: "Before the reply began, coherence was lower in the inherited half in X of N pairs. Exploratory. The information was present in time on these pairs. This does not show that a pause would have helped."
- Otherwise: "Before the reply began, coherence gave no reliable indication (X of N pairs lower in the inherited half). Exploratory. A result on the whole reply does not show the model could have paused in time."

**A1.7 One run.** Primary model: Llama-3-8B-Instruct. Layer: `int(0.8 × layers)`, no other layer tried. Conventions as coded: sign-flip permutation on the mean with 10,000 draws, seed 4242, 2,000 bootstrap resamples over pairs, orientation AUC over each pair's two orientations. The bridge script runs once on the frozen gold file. A crash before output may be rerun. A completed run may not. Replication model: `mistralai/Mistral-7B-Instruct-v0.3`. Verify its scoring path on fixtures and record the exact checkpoint revision before it scores real pairs. A positive result is stated for the first model only until the second passes the same rules.

**A1.8 Rehearsals.** Fixture runs, smoke runs and runs on published examples are rehearsals and are never reported as evidence. No real pair is shown to any model before the freeze.

**Verdict.** Read top to bottom. The first row that applies is the verdict. Flags and the length fit are reported under every verdict.

| # | Condition | Verdict |
|---|---|---|
| 1 | Fewer than 50 decided targets, fewer than 70% of submitted targets decided, or fewer than 10 agreed placebos | No run |
| 2 | Either primary test at or above 0.01, AUC lower bound at or below 0.5, or wrong direction | Null. Publish with traces |
| 3 | Placebo flagged (A1.3) | Not supported. Sensitive to irrelevant edits |
| 4 | `length_p < 0.05`, or length not estimable (A1.4) | Positive verdict withheld. Not separated from length |
| 5 | Rows 1 to 4 clear, and every leave-one-family-out verdict agrees | Correlate found. Correlational, one model |
| 6 | Rows 1 to 4 clear, and at least one leave-one-family-out verdict differs | Correlate found, fragile |

**Freeze record.** To be completed before scoring.

| Item | Value |
|---|---|
| Pair file SHA-256 | |
| Gold file SHA-256 | |
| Analysis code commit | |
| Primary checkpoint revision | |
| Replication checkpoint revision | |
| Date frozen | |
| Coordinator | |
| Reviewer 1, Reviewer 2 | |

---

## Amendment A2 (2026-12-01): what the early reading shows, and a second reply

Adopted before any real pair has been written or scored. The verdict table, cutoffs and primary test in A1 are unchanged.

**A2.1 The early reading.** The reading before the first reply token never sees the reply. If it differs between the two halves of a pair, the change in context registered before the reply began. It does not show the model identified which reply was justified. The first fixed sentence in A1.6b is replaced:

- More pairs lower where the reason had changed, sign test below 0.05: "Before the reply began, coherence was lower in the context where the reason had changed in X of N pairs. Exploratory. The change registered before the reply. This reading never sees the reply, so it does not show the model identified which reply was justified, or that a pause would have helped."

The second sentence keeps its meaning. For this reading and for A2.2, the first sentence also requires more than half of all pairs, with ties counted against it.

**A2.2 A second reply.** With one reply per pair, a positive primary result cannot fully separate two readings: this reply no longer fits, or a reason-relevant change lowers the score for any reply. Placebos rule out irrelevant changes. They do not rule out the second reading. So each target may carry a `reply_alt`: the natural reply once the fact has changed. The runner scores both replies in both contexts and reports, per pair, the shift for the registered reply minus the shift for the alternate. If coherence follows fit, that difference is negative. If it only reacts to the change, it is near zero.

This check is exploratory and never changes the verdict. Which reply fits which context is set by the author, not by blind review, and the report says so. It gets one of two fixed sentences, switching on a sign test at 0.05:

- "In X of N pairs, the coherence shift for the registered reply was lower than the shift for the alternate reply. Exploratory. Coherence followed the fit between reply and context on these pairs. Which reply fits was set by the author, not by blind review."
- "Coherence did not reliably follow the fit between reply and context (X of N pairs). Exploratory. A difference on the registered reply may reflect the change in context and not that this reply had become unjustified."

A "correlate found" verdict reported without a passing fit check is stated with the second sentence beside it.

**A2.3 Plain statement of the study.** Lyra tests whether a fixed internal score changes when the evidence supporting an otherwise identical reply changes. It also measures whether that difference is detectable before the reply begins. The blind study tells us whether the signal tracks human judgments. A later intervention would be needed to show that pausing improves an answer.
