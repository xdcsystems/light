# Learnability Probe Results (`PR-PROBE-01..06a`)

Board measurements that decide whether the 256-neuron BioCore network can be trained at all. All runs: CoolPi RK3588, CPU FP64 backend,
in-memory copy of gen-0, `.bion` A/B slots untouched. Jobs 185-190 ran with frozen weights (`da_stdp_gate=0`, **no training**); job 191
is the first learning probe, see [Learning Probe](#learning-probe-pr-probe-06-part-6a-job-191). Raw reports: `probe_*.{md,json}` in the
bridge `outbox` folder of each job. The probe code lives on `feat/probe-02-decaying-syn-current` and is not merged into `feat/bio-ai`.

## Common Setup (jobs 185-190)

- Seed `0x2026122400000001`, gen-0 SHA-256 `d002a5961597d9085caeac76f3db916eec512861ad507b072ee1f071431e2f9b`.
- 256 neurons, 1024 synapses, 84 excitatory synapses onto the readout group; 100 trials per point, 1000 warm-up ticks, 400 ticks/trial.
- `P1`: readout spikes strictly increase over `w = 0.02, 0.45, 1.0, 2.0, 3.8`. `P2`: `0.45 -> 0.49` gives disjoint 95% CIs.
- `P3`: a bias `< 8.0 nA` exists where `P2` passes and the group is silent without stimulus.
- `P4`: correct basal ganglia channel in two opposite situations, `>= 0.90` in each. `RUNAWAY`: spikes left in the final
  10 ms after the stimulus.
- Thresholds were never changed between runs. Job 188 (`5eaaa4a`) was a script fix and review without a measurement.
- Job 187 ended as `GATES_FAILED` only because the probe script returned 1 from `cleanup()` after all reports were written.

## Results

| Job | Commit | Configuration | P1 | P2 | P3 | P4 | RUNAWAY |
|---|---|---|---|---|---|---|---|
| 185 | `0c1c321` | no synaptic decay (production default) | FAIL | FAIL | FAIL | FAIL (legacy) | not measured |
| 186 | `f9c65aa` | `tau_syn` 2 ms | FAIL | FAIL | FAIL | FAIL (legacy) | STABLE (bias 0 only) |
| 186 | `f9c65aa` | `tau_syn` 5 ms | FAIL | FAIL | FAIL | FAIL (legacy) | STABLE (bias 0 only) |
| 186 | `f9c65aa` | `tau_syn` 10 ms | FAIL | FAIL | FAIL | FAIL (legacy) | STABLE (bias 0 only) |
| 187 | `dc346db` | **Variant V**: 5 ms, `g_axial` 1.0, async input | PASS | PASS | PASS | FAIL (legacy) | STABLE (0 / 6 / 7.5 nA) |
| 187 | `dc346db` | Variant G: 5 ms, `g_axial` 0.25, async input, OU noise 0.5 nA | PASS | PASS (3/4 seeds) | PASS | FAIL (legacy) | STABLE (noise off) |
| 189 | `45f9875` | P4 with situational context | - | - | - | **PASS 20/20** | - |
| 190 | `0c5be76` | Variant V, independent `rng_seed` per extra seed | PASS 4/4 | PASS 4/4 | - | - | STABLE (0 / 6 / 7.5 nA) |

Mean readout spikes per trial at bias 6.0 nA:

| Configuration | `w=0.02` | `0.45` | `0.49` | `1.0` | `2.0` | `3.8` |
|---|---|---|---|---|---|---|
| No decay | 0 | 0 | 0 | 0 | 0 | 0 |
| 2 ms | 0 | 0 | 0 | 3.78 | 40.06 | 42.00 |
| 5 ms | 0 | 0 | 0 | 21.00 | 42.00 | 42.00 |
| 10 ms | 0 | 0 | 0 | 25.54 | 42.00 | 42.00 |
| Variant V | 0 | 6.48 | 11.75 | 21.02 | 22.38 | 26.16 |
| Variant G | 0.01 | 1.07 | 1.64 | 17.37 | 21.95 | 28.93 |

`P2` across four seeds at 6.0 nA, job 187 (mean and 95% CI, `0.45 -> 0.49`; gap = distance between the intervals):

| Seed | Variant V | Gap | Variant G | Gap |
|---|---|---|---|---|
| base | 6.48 [6.07, 6.89] -> 11.75 [11.26, 12.24] | +4.37 | 1.07 [0.85, 1.29] -> 1.64 [1.39, 1.89] | +0.10 |
| `0x1111...` | 6.67 [6.26, 7.08] -> 11.98 [11.53, 12.43] | +4.45 | 1.03 [0.84, 1.22] -> 1.66 [1.42, 1.90] | +0.21 |
| `0x2222...` | 6.18 [5.78, 6.58] -> 11.51 [11.10, 11.92] | +4.52 | 1.09 [0.89, 1.29] -> 1.61 [1.37, 1.85] | +0.08 |
| `0x3333...` | 6.35 [5.93, 6.77] -> 11.78 [11.39, 12.17] | +4.62 | 0.95 [0.78, 1.12] -> 1.32 [1.11, 1.53] | -0.01 (FAIL) |

In job 187 the extra seeds changed only the async-input and noise seeds. Job 190 repeated Variant V with an independent `rng_seed` for each
extra seed; the base seed reproduced job 187 exactly:

| Seed | Variant V, job 190 | Gap |
|---|---|---|
| base | 6.48 [6.07, 6.89] -> 11.75 [11.26, 12.24] | +4.37 |
| `0x1111...` | 6.62 [6.21, 7.03] -> 11.97 [11.52, 12.42] | +4.49 |
| `0x2222...` | 6.19 [5.80, 6.58] -> 11.37 [10.96, 11.78] | +4.38 |
| `0x3333...` | 6.38 [5.96, 6.80] -> 11.80 [11.43, 12.17] | +4.63 |

Operating range, all of `P1`, `P2` and silence together: Variant V `4.0..7.5 nA`, Variant G `5.0..6.5 nA`. The reported
`best_bias_na = 2.0` of Variant V satisfies `P3` as defined, but `P1` fails there; use 6.0 nA.

`P4` with context (20 fixed seeds, 500 updates, 100 evaluation trials per situation): context `20/20` with `100/100` in both
situations; no context `0/20`; random reward `0/20`; rule reversal `0/20` (informational). The legacy `P4` evaluated both situations
from one shared state and could not be passed by construction.

Code status at `0c5be76`: `build_sh` (incl. `clang-tidy`), `rules_lint`, `audit_licenses` and `board_probes` pass; board review
APPROVE with 0 blocking findings. The reviewer asks for unit tests and a rebuilt TSAN run on this commit before any merge.

## Learning Probe (`PR-PROBE-06`, part 6a, job 191)

Verdict **PASS**, no stop condition. Commit `8f9cb57` (2026-12-25), 454.5 s, 70.7 ms per trial, CPU only, in-memory copy of gen-0.

- Variant V, bias 6.0 nA, no noise. 84 target synapses (42 for situation A, 42 for B) start at `0.86`; 21 readout neurons.
- One trial is 400 ticks with one dopamine pass. Forward rule: A `+0.25`, B `-0.25`; reverse rule: the opposite. A and B alternate.
- Between trials the post-warm-up state is restored, `w_curr` is kept, `e_ij` is reset. Evaluation: `da_stdp_gate=0`, 200 trials per
  situation, the same input noise before and after training. Every run starts from a fresh copy of gen-0.
- Seeds: gen-0 `0x2026122400000001`, probe master `0xa0b1c2d3e4f50617`. One seed only.

| Metric after 1000 pairs | Expected | Forward | Reverse |
|---|---|---|---|
| Weight A, mean [min, max] | up / down | 0.863481 [0.862945, 0.864018] | 0.856551 [0.856047, 0.856966] |
| Weight B, mean [min, max] | down / up | 0.856625 [0.856162, 0.857097] | 0.863487 [0.863021, 0.864001] |
| Weight gap A - B | magnitude 0.0035..0.015, forecast 0.0073 | +0.006856 | -0.006936 |
| Weight change per trial | about 3.7e-6 | 3.43e-6 | 3.47e-6 |
| Mean `e_ij` per trial (derived from the weight change) | - | 0.000686 | 0.000694 |
| Response A before | - | 0.4950 [0.4811, 0.5089] | 0.4950 [0.4811, 0.5089] |
| Response A after | - | 0.5090 [0.4949, 0.5232] | 0.4886 [0.4747, 0.5025] |
| Response B before | - | 0.4979 [0.4828, 0.5129] | 0.4979 [0.4828, 0.5129] |
| Response B after | - | 0.4960 [0.4808, 0.5111] | 0.5081 [0.4931, 0.5231] |
| Response difference A - B, before -> after | still near zero | -0.0029 -> +0.0131 | -0.0029 -> -0.0195 |
| Largest change among the other 940 synapses | reported | 0.005569 | 0.005750 |
| Input spike drift A / B | at most 5% | 0.0061% / 0.0181% | 0% / 0.0060% |

Response is the fraction of readout neurons that fired, with a 95% CI.

- Controls, 200 pairs each: dopamine `0` and `da_stdp_gate=0` changed no weight, compared bit by bit.
- With the forward weights: no spikes without stimulus, `RUNAWAY` STABLE at 0 / 6 / 7.5 nA with synchronous input, all flags `0`.
- An independent x86 run of the same patch and seeds gave the same printed values, so board load affects only the run time.
- Gates pass after one `clang-tidy` auto-fix round that did not change the logic; board review APPROVE with 0 blocking findings.

This shows that the weights move in the right direction. It does not show that the network learned to tell the situations apart: the
response intervals before and after overlap, and the largest change of a non-target weight exceeds the mean target change (about 0.0034).

Next: parts 6b and 6c (8000 pairs, two seeds) and 6d (random dopamine sign). Pass criteria were fixed before the runs: weight gap at
least `0.03`; change of the response difference at least `0.08` with a 95% CI that excludes zero; with a random sign the gap stays within
`0.006` and the response change within `0.04`; controls bit-exact; silence, `RUNAWAY`, flags and weight bounds as in 6a.

## Decisions (2026-12-24)

- **Variant V is the reference configuration.** `g_axial = 1.0` stays a probe-only CPU setting; production default is still `0.25`.
- Variant G is the fallback; no further measurements planned.
- `P4` uses the situational-context procedure from `PR-PROBE-04`.
- The learning probe `PR-PROBE-06` is approved for CPU only, on a copy of the network, Variant V. No other training.

## Limits of These Results

- Mali parity, soak and the 300K cortex were not tested with synaptic decay or `g_axial = 1.0`.
- `P4` receives ready-made situation features; it does not show that the spiking network can produce them.
- `RUNAWAY` uses synchronous input without OU noise, so it covers neither the async input of Variant V nor the noise of Variant G.
- Jobs 185-190 used frozen weights. Job 191 confirms the direction of weight change on one seed and 1000 pairs, not a learned response.
- Silence and `RUNAWAY` after learning were checked on the board only for the forward weights.

## Estimates for Training (x86, frozen weights, not a board result)

- With core constants (rate `0.02`, dopamine `<= 0.25`) a weight moves by about `4e-6` per 20 ms trial. Job 191 measured `3.4e-6..3.5e-6`.
- With half of the inputs active, the group is silent at `w <= 0.70`, so there is nothing to reinforce; 0.86 is the planned start.
- `target_ticks = 60000` (3 s of network time) in `phase1_retina.ini` and `phase2_curator.ini` would move a weight by only
  `0.0003..0.002`, while `P2` resolves a shift of `0.04`. Revisit these durations before Phases 1 and 2.
- P4 rule reversal on a numpy model: 500 updates per rule `0/40`, 1000 `4/40`, 2000 `40/40`. Relearning is slower than learning.
