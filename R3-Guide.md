# R3 replication guide

This is the self-contained numerical supplement on adviser choice under shifting task demand. No network access, participant data, model APIs or credentials are used by the simulations. The random draws in R3 are disjoint from the previous study and its diagnostic audit. This is internal validation under the same model. PLAN.md is an internal prospective analysis note, not a public preregistration. OpenAI Codex assisted with design, derivations, implementation, execution, visualization, and documentation.

## Inspect the supplied results

On a 64-bit system with Python 3.13.14, use a virtual environment in a fresh copy. The original environment used Windows. CSV files are readable without installing anything. To check the archived values and regenerate figures, run

```sh
python -m pip install -r requirements.txt
python check.py
python figures.py
```

## Reproduce from seeds

In another copy of this directory, omit results/ or move it aside before running these commands. Nothing in the original results/ is needed. Existing outputs with the same names will be replaced.

```sh
python online.py 4
python observe.py
python check.py
python figures.py
```

Use fewer or more threads as available. The first run compiles the Numba kernel. Allow several minutes. The two complete calculations on the original computer used 10 and 8 worker threads for the online simulator. Neither graphics nor file dates are used to assess numerical agreement. The optional figures/ outputs are vector PDF, EPS and high-resolution PNG. No external code from a prior version is required.

## Files and estimands

- kernel.py implements synchronous choice, immediate feedback, the network and all score updates. online.py tunes, calibrates, freezes and evaluates them. observe.py reconstructs likelihoods, derives the exact two-person label threshold using a Fourier inversion, enumerates the parity example, simulates paired probe histories and replays passive observations. check.py tests invariants and recomputes all primary and secondary simultaneous intervals.
- Each of dev, cal, test and missing has a compressed NumPy archive and a CSV of means. Use numpy.load with allow_pickle=False. The arrays are value (world by condition), tau (baseline length) and keys (JSON strings containing graph, view, path, rule, parameter, fallback and label availability). Value integrates over the current job and outcome given the chosen adviser. Only the main outcome by world and the means of secondary metrics are stored. Additional world metrics can be regenerated in online.block before subsetting. The 1102 evaluation settings include deliberately identical controls. A private policy is repeated for each standard graph and checked for identity. Never count those repeats as extra worlds.
- FIELDS in kernel.py orders the auxiliary metrics. actual is realized success, optimal and target are shares choosing the current best and paired adviser, exploration is the oracle-to-exploration gap, structural is reserved (always zero), and residual includes the entire gap after exploration. late, early and finish give rounds 61–120, 1–15 and 46–60. retention and strong refer to the common or minimum multiplier and the fraction below .80. Interpret the latter as triggering only for adaptive rules or resets. first10 and censored record first recovery within .02 of the exploration ceiling over a ten-round average or the code 61 and an indicator of no recovery. Other metrics refer to the first 60 rounds.
- The five standard graphs are ring, random, small, pref and full. ring2 through ring22 are additional ring degrees. A pools a closed neighborhood, T matches domains, O retains own singleton outcomes, M keeps self and as many neighbors as T with random identities, P uses only private outcomes. Path codes S, L, P, F are steps to 0, .25, .75 and 1. Q, G ramp to .75 and 1. D steps at 30. U uses imbalanced sizes. R returns at 61. Fallback codes -1, 0, 1, 2, 3 and 4 mean ordinary, unfiltered pooling, freeze, private, advance without data and sender-specific thinning. Missing tags and erroneous persistent tags are different interventions.
- selection.csv and lock.json show parameter selection. cal_means.csv contains the calibration of hard reset. main.csv gives the 15 T-minus-comparator estimates. increment.csv gives the ten changes from stable to full step. Both are paired over 512 worlds. The two families are adjusted separately. separate.csv tunes individual views. half_life.csv gives direct and stable-adjusted differences between scaled and fixed memory. density.csv gives level and effect estimates including ring controls. tags.csv gives the true-domain oracle ceiling of equal reporting rows computed from observed tag groups. tags.npz has raw (world, small or full, error level, success and ceiling), the private outcomes and error grid. Percentages end in pct or label accuracies. Differences, losses and their limits are percentage points. Level values and ceilings use fractions in the means, selection, density and tags files.
- probes.npz holds arrays by reflection, with axes horizon, score (contrast, IH, INH, mis, single, private, tagged), world. paired_probes.csv compares scores on identical worlds. The wrong likelihood fixes x at .125 against .875. Passive arrays are world by reflection, horizon (60 or 120), and score (moment, conditional, single, private). Passive calculations reproduce the original online value in each world. They use the same conditional count scorer without claiming optimality under adaptive history.
- graphs.npz contains data (design, switches, reflection, horizon, score, history) and B (design, switches, receiver, reporter). Rows are paired over hypotheses, graph levels and horizons. Scores are local, joint and wrong. The latter uses four flipped signs for the quadratic weights. The nonzero-column equivalence is evaluated under the true signs. Each graph design is a cluster. 32 design draws with replacement need not be distinct graphs. patterns.csv lists counts, ranks and norms. decisions.csv converts paired accuracy to the expected excess loss of prescribing one action per 12-member class after exchanging 0, 3 or 6 members of each. These are analytical evaluations on simulated scores, not independent payoff measurements.
- parity.npz stores the 6 by 8 observation matrix, signs, distinct H patterns, their exact probabilities in both directions, and scores (horizon, third moment or joint likelihood or triple-zero likelihood, world). All probes use equal priors and ties receive half credit. Probe horizons are 60 and 240, reflections 0 and .25 versus their complements. A blank threshold in exact_threshold.csv denotes unattainability. Each condition pairs the two directions on the same random uniforms. Outside main.csv and increment.csv, intervals are unadjusted t intervals. Normal-approximation limits near boundaries may extend outside the unit range.
- The matched-seed design isolates numerical variation under the model. It provides no empirical validation for the behavior of human workers. All code and values are for research inspection.
