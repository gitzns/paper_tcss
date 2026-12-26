# Team advice under shifting task demands

## Current study · Revision 3

**When Does Shared Reputation Improve Adviser Choice?**

The latest study connects identifiability, direction error and the loss from having to issue common recommendations. It uses new and disjoint seed streams. All observations are synthetic.

- [Download the complete R3 replication package](R3-Replication.zip) with Python source, environment versions, simulation outputs, tables, plotting code and numerical checks.
- [Review the internal analysis plan](R3-PLAN.md) and inspect the [15 primary comparisons](R3-main.csv) or [10 changes relative to stable demand](R3-increment.csv).
- [Read the data dictionary and reproduction instructions](R3-Guide.md). After extracting the zip, run the commands from that directory. R3 needs no code or data from the earlier release.
- [Check the matched contrasts](R3-check-bridge.py) in Table VI and the finite-sample bounds in Section V-C. Run `python R3-check-bridge.py R3-Replication.zip` with NumPy installed, without unzipping the archive. The [matched table](R3-Table-VI.csv) is a descriptive analysis of the same published results. Its additional summaries were computed after the main comparisons. The archive is unchanged.

Relative to pooled advice, the benefit of domain filtering shrank after a reversal. Relative to private learning it grew. A fixed three-round memory performed better than adaptive memory in the four sparse families. The result changed with degree in a controlled ring comparison. These findings concern the specified model, not an observed effect on human teams.

The files named R3 refer to this revision. The unprefixed scripts and data below retain the [earlier release](https://github.com/gitzns/paper_tcss/tree/e0ec45bd88b30e641c4f2313011ec367fa779d16) for reproducibility. Do not mix releases.

## Earlier study · Revision 2


### Shared reputation and adviser rankings under changing task demands

Reproduction materials for a computational study of domain information, network aggregation and memory. All data are synthetic. No human participants, model API, credentials, or external datasets are needed. This repository contains research materials only. It makes no claim of journal acceptance.

## Quick start

Use a fresh directory and Python 3.13.14. The original calculation used 64-bit Windows. From the repository root, install the pinned packages in a virtual environment and run

```sh
python -m pip install -r requirements.txt
python restore.py
python check.py
python figures.py
```

The restore script uses only the standard library and verifies the three input files against SHA256SUMS. The figures appear as vector PDF and EPS and preview PNG files in figures/. To recompute the summary tables from the stored arrays, run `python analyze.py` and `python audit.py`. The latter replays the same test seeds. Extract summaries.zip directly to read the tables without Python. The evaluation unit is an independent simulated world or a paired set of reflected histories.

## Rebuild from seeds

In a separate fresh copy, skip restore.py and run these commands. The second argument after teams.py is a thread count. Lower it to 1 on a single-core machine. Numba compiles on the first run. Expect several minutes on a multicore computer.

```sh
python probes.py
python teams.py all 4
python analyze.py
python audit.py
python check.py
python figures.py
```

These commands write to results/ and figures/ and may overwrite regenerated outputs. No archived results are inputs to this route. The block order in teams.py is development, calibration, evaluation, then missing labels. Separate SeedSequence roots 91301, 91303, 91302 and 91304 are crossed with the zero-based world index. Probes use 91401 and 91402. Dependence across conditions is deliberate. Small numerical differences across platforms are possible.

## Reading the files

- plan.md records the internal comparison plan. It is not a public preregistration. Additional graph audits, tag swaps and passive replay diagnostics are exploratory.
- probes.py computes exact two-person risk and detection, paired replay and the regular-network experiment. Fields in detection.csv, risk.csv and thresholds.csv are probabilities. A sufficient right-hand side above one gives no guarantee. In replay.csv and network_test.csv, acc is mean correct direction with ties receiving one half and lo/hi are unadjusted paired-world 95% t limits. The paired binary probes record a focal adviser vs all other choices. Target mode sets the focal probability to 1/n. Network matrices are in network_test.npz under B0 to B3. Each replay array has axes world, horizon (60 or 240), view (public, singleton, private, domain, contrast). Network outcomes have the same axes with local and joint views.
- teams.py contains the synchronous simulator, graph construction, random streams and grid selection. auxiliary.zip contains calibration, development, missing-label and both replay archives. test.npz holds the main test results. Use numpy.load with allow_pickle=False. The teams archives have keys (JSON strings listing graph, view, path, rule, parameter, fallback, release probability), metrics (names), values (world by condition by metric), tau (number of baseline rounds) and paths (condition by post-onset round by value, optimal, retention and strong, averaged over worlds, test only).
- A pools closed neighborhoods. T restricts to matching domains. P uses private outcomes on all graphs and is computed once. O uses a requester's own action on singleton batches. M keeps the same reporter count as T and samples neighbors without using domain. S stays stable. L, P and F step to 0.25, 0.75 and 1. Q and G ramp to 0.75 and 1. D steps at round 30. R returns to baseline at round 61. U uses an unbalanced full step. Fall back codes -1, 0, 1, 2, 3 and 4 mean ordinary, pool, freeze, private, advance without data and thin independently by sender.
- value is the expected reward of the sampled choice integrated over demand and noise. actual, optimal and target measure realized success, best-adviser choice and partner choice. exploration, structural and residual partition the gap to the oracle. The structural component is separated for A on F and U in the test block only. Else residual is the full gap after exploration. late, early and finish correspond to rounds 61–120, 1–15 and 46–60. retention and strong describe the common multiplier or minimum local multiplier and the fraction below 0.80. Only use them as alarm diagnostics for adaptive discounts and resets. first10 is the first end of a 10-round window within 0.02 of the exploration-constrained optimum, coded 61 if missed. censored flags misses. Other primary metrics refer to rounds 1–60.
- analyze.py writes the four mean tables, tuning.csv, calibration.csv, controls.csv, algorithms.csv, paired.csv, sensitivity.csv and primary.csv. The three primary differences compare T scaled with A scaled, P scaled and T fixed, respectively, on the full step. Primary intervals use the paired world t critical value at 1 minus 0.025/15. All other intervals are pointwise. Differences and interval endpoints in these contrast tables are in percentage points. Mean rates are fractions. loss60 is the expected number of oracle successes forgone per requester. return61 is mean success on the second half of R.
- audit.py writes graphs.csv, labels.csv and passive.csv plus world rows. Labels exchange the first k indices per paired domain. Passive outcomes use the same complete pooled policy logs under reflected paths. The action moment weights endogenous decisions by their recorded propensity. These tests use a known evaluation window.
- check.py tests the finite graph equivalence on toy cases, error monotonicity, lock-independent invariants, fixed-24 equivalence at slope zero, a stored trajectory, decomposition, missing-label endpoints and primary signs.

## Main result

In 512 held-out worlds per condition after a full step, the scaled domain filter gained 7.93–15.77 percentage points over the scaled pool and 2.43–6.70 over private learning. Against the selected three-round fixed half-life it lost on four sparse networks and gained on the complete graph. These comparisons describe simulated policies under specified observation constraints. They do not estimate an effect on human teams.

OpenAI Codex assisted with code, experimental design, analysis and documentation. The simulations use numerical random draws throughout.
