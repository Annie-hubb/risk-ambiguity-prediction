# Experiment 2: Data Structure and Cleaning Notes

Source: github.com/DVS-Lab/risk-ambiguity-DataInBrief (BIDS format). Task description: Wyngaarden et al. 2025, *Data in Brief* (PMC12275066).

## Files

`beh_risk_amb_Exp2/` contains 287 participant folders `sub-<Prolific ID>/` (Exp 2 has no `beh/` subfolder). Each participant has 4 tasks, each with a `.tsv` data file and a `.json` column description:

| File | Rows per person | Content | Use in this project |
|---|---|---|---|
| `task-risk_run-1_beh.tsv` | 60 | Risk block: lottery vs $3 for sure | Fitting alpha (only use) |
| `task-amb_run-1_beh.tsv` | 90 | Ambiguity block: known-probability lottery vs occluded lottery | Prediction target |
| `task-learn_run-1_beh.tsv` | 90 | Ambiguity learning block with feedback | Not used for now |
| `task-memory_beh.tsv` | – | Memory task | Not used |

Also `participants.tsv` (age, sex, race) and `phenotype/` (questionnaires).

## Risk block columns

| Column | Meaning | Notes |
|---|---|---|
| `Blocktype` | Always "Risk" | |
| `tnum` | Trial number 0–59 | |
| `rt` | Response time (ms); NA = no response | Max about 4.5 s, likely the time limit |
| `color` | red / blue / green | **Color-to-distribution mapping is counterbalanced across participants**; analyze `dist` |
| `winprob` | Lottery win probability, 0–1 | Has float noise (0.6000000000000001); round to 2 decimals |
| `select` | Chosen side, left/right; none = timeout | |
| `dist` | wide / narrow / skew: shape of the probability distribution for that set of 20 trials | wide clusters at the extremes, narrow around 0.5, skew around 0.7 |
| `side` | Side the lottery was on, formatted `[""left""]` | Extract with a regex |
| `response` | f = left, j = right | |

Choice coding: `chose_risky = (select == side)`. Amounts are fixed: the lottery pays $7 or $0, the safe option pays $3. **Every participant saw exactly the same 60 probabilities** (in a different order).

## Ambiguity block columns

`Blocktype, tnum (0–89), rt, color, winprob, Amb, choice, dist, side, response`

- `winprob`: win probability of the **known** lottery. Set by a staircase: starts at 0.5, drops 10% after a known-lottery choice, rises 10% after an occluded-lottery choice, and the step halves after two reversals. So it depends on the participant's previous choices and converges near each person's indifference point.
- `Amb`: `[0.25,0.75]` = partial occlusion, `[0,1]` = full occlusion. These are the only two ambiguity levels.
- `choice`: risk / Ambiguous. Both options pay $7; **there is no $3 safe option**.
- `side`: side of the known lottery (no odd quoting here).
- Structure: 3 colors × 2 ambiguity levels × 15 trials, in blocks of 15.

## Issues found during cleaning

1. **Duplicate data**: `sub-6365b83b80397324720dc562` has 120 rows in the risk file (two full runs with different distribution orders; the first run has 2 missed responses). We keep the first run, since it is the participant's first exposure to the task and comparable to everyone else.
2. **Missing-value trap in the ambiguity block**: in 163 trials with no response, `choice` is filled in as "Ambiguous" by default. Left as is, this inflates the share of occluded-lottery choices.
3. **Missing responses**: 160 risk trials (0.9%) and 163 ambiguity trials (0.6%), spread across most participants (at most 14 for one person).
4. **Anticipatory responses**: RT < 200 ms in 50 risk trials and 309 ambiguity trials, concentrated in a few participants. 5 people have more than 20% anticipatory trials.
5. **Attention check**: the 8 risk trials with p = 0 or p = 1 have a clear correct answer. 6 people got more than half of them wrong.
6. **Extreme participants**: 1 person always chose the safe option in the risk block (`sub-5bca2688526bab000199550a`, even at p = 1). Nobody always chose the lottery.

## What the design means for the research question (discuss in the report)

- **Fixed amounts**: alpha only determines the indifference probability p* = (3/7)^alpha. Since everyone saw the same probabilities, alpha is almost a monotone transform of the acceptance rate (Spearman ρ ≈ 0.91–0.96 depending on the fitting method). What alpha adds is mainly separating preference (p*) from noise (beta).
- **Both ambiguity-block options pay $7**: with SV = p·V^alpha, both sides share the same 7^alpha. The value difference is 7^alpha·(p − p_amb), so alpha cannot change which option is better; it only scales the difference, acting like choice consistency. Theoretical prediction: if alpha helps, it should show up as an alpha × p interaction, not a main effect.
- **No amount feature**: amounts are constant, so the baseline trial features are p, ambiguity level, and distribution shape.
- **Staircase**: ambiguity-block choices are designed to hover around 50%, which limits how predictable they are; AUC will not be very high.
