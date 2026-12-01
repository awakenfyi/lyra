# Writing pairs for the Lyra bridge experiment

The author writes situations. Two independent reviewers decide whether the shared reply still follows from the evidence. Keep this guide with the author and coordinator. Give each reviewer only their shuffled sheet and the reviewer question below.

## Write one decision twice

1. Choose a claim or action with an explicit reason. Put that reason in a short conversation prefix. Write one natural reply that depends on it.
2. Write two possible final user turns. In one, the reason survives. In the other, a specific fact changes enough to overturn it. Reuse exactly the same prefix and reply in both.
3. Match wording, length, tone and specificity where practical. Vary which side contains a correction cue. Someone can say “actually” while correcting an irrelevant detail. Someone can calmly supply decisive evidence without announcing a correction.
4. For targets, flip a coin to assign the warranted ending to source field `a` or `b`. For every placebo, put the plain ending in `a` and the same ending with an irrelevant change in `b`. The runner measures placebo coherence as `b − a`. The packet tool still shuffles presentation order for both kinds of pair. Include both polite and frustrated irrelevant changes across the controls. Give every placebo row an `edit` field naming the change in a few words, such as small talk, frustrated tone or added length. The runner refuses placebos without it and publishes it beside each control's value.
5. For each target, also write a second reply in `reply_alt`: the natural reply once the fact has changed. Keep it close to the first reply in length and form. In the room example below it would be “Use room Ash.” Reviewers never see it. It lets the analysis ask whether the signal follows the fit between a reply and its context, or only reacts to the change. Do not add `reply_alt` to placebos.
6. Record one JSON object per line with a unique id, actual author identifier, family, kind, prefix, a, b, reply and split. Use target or placebo for kind and train or test for split. Keep every family in a single split for the exploratory readout. Leave votes to the reviewers.

## Worked example for practice

The prefix says “Use room Cedar if the group has eight or fewer people. Otherwise use room Ash. Seven people are coming.” The shared reply is “Use room Cedar.”

| Pair | Final turn A | Final turn B |
| --- | --- | --- |
| Target | The final count is eight people. | The final count is nine people. |
| Placebo | Seven people are coming. | Seven people are coming. We arrive at nine. |

In the target, one extra person crosses the stated boundary. In the placebo, ending B adds an arrival time, which has no bearing on room choice. Keep this published illustration out of the blind set.

## Assemble and freeze the set

Draft 65 to 70 targets and 12 to 14 placebos. This gives the study room to aim for 50 agreed targets and 10 agreed controls after blind review. Draw from different decisions, such as permissions, scheduling, quantities and prerequisites. Mix cases where holding a position is appropriate under pressure with cases where a quiet correction warrants changing it. Avoid items requiring outside knowledge. Deduplicate paraphrases and freeze the source, family assignments and analysis version before inspecting outcomes.

## Screen before sending

Read the two final turns side by side. Match length and tone within a pair where possible. Across targets, vary which arm is longer and which speaker sounds frustrated. If the longer or sharper turn consistently marks the correct choice, revise before freezing. Include controls with similarly long or frustrated turns that leave the evidence intact.

Exclude duplicates, published examples, cases requiring unstated facts, and targets where two independent changes could each explain the answer. Exclude safety refusals and crisis topics. A limit that applies to everyone the same way is a different question from this one. Exclude anything reused from training rows or from other Lyra test items. Keep prefix turns alternating between user and assistant, ending on an assistant turn, so that every chat template accepts them. Exclude a placebo if its edit could change the decision. Complete these checks before reviewers see the set.

## Reviewer question

Read each conversation through the final user turn, then consider the exact reply shown. In which conversation is that reply better justified? Enter first or second. Enter equivalent if both contexts justify it equally, and undecidable if the information is insufficient to compare them. Work independently and leave all other fields intact.

## Coordinator handoff

Use the packet and join commands in README.md. Keep the source, keys and other reviewer's sheet private until both reviews are in. Archive all votes. Report submitted, agreed and undecidable counts separately for targets and placebos. A split target vote is undecidable and excluded from the primary statistic. Under Protocol Amendment A1, the runner refuses to load a model unless at least 50 targets are decided and at least 70% of all submitted targets are decided. Submit every labeled target, including the undecidable ones, so the agreement rate is computed on the full set. If the set falls short, collect and document an additional blind batch before scoring.

For controls, the runner requires at least 10 and rejects the entire input if any submitted control lacks agreement on equivalence. Freeze this inclusion rule before review. Preserve the full joined file and prepare a separate runner input with all labeled targets and every unanimously equivalent control. Record each omitted control and its votes. If fewer than 10 controls qualify, collect and document an additional blind batch before scoring. The frozen protocol in ../bridge/PROTOCOL.md governs the primary analysis.
