# Learnability Probe Results (`PR-PROBE-01..05`)

Board measurements that decide whether the 256-neuron BioCore network can be trained at all. All runs: CoolPi RK3588, CPU FP64 backend,
in-memory copy of gen-0, `da_stdp_gate=0`, `.bion` A/B slots untouched, **no training**. Raw reports: `probe_*.{md,json}` in the bridge
`outbox` folder of each job. The probe code lives on `feat/probe-02-decaying-syn-current` and is not merged into `feat/bio-ai`.

## Common Setup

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

## Decisions (2026-12-24)

- **Variant V is the reference configuration.** `g_axial = 1.0` stays a probe-only CPU setting; production default is still `0.25`.
- Variant G is the fallback; no further measurements planned.
- `P4` uses the situational-context procedure from `PR-PROBE-04`.
- The learning probe `PR-PROBE-06` is approved for CPU only, on a copy of the network, Variant V. No other training.

## Limits of These Results

- Mali parity, soak and the 300K cortex were not tested with synaptic decay or `g_axial = 1.0`.
- `P4` receives ready-made situation features; it does not show that the spiking network can produce them.
- `RUNAWAY` uses synchronous input without OU noise, so it covers neither the async input of Variant V nor the noise of Variant G.
- Weights were frozen everywhere: these runs show that weights are distinguishable, not that training moves them the right way.

## Estimates for Training (x86, frozen weights, not a board result)

- With core constants (rate `0.02`, dopamine `<= 0.25`) a weight moves by about `4e-6` per 20 ms trial.
- With half of the inputs active, the group is silent at `w <= 0.70`, so there is nothing to reinforce; 0.86 is the planned start.
- `target_ticks = 60000` (3 s of network time) in `phase1_retina.ini` and `phase2_curator.ini` would move a weight by only
  `0.0003..0.002`, while `P2` resolves a shift of `0.04`. Revisit these durations before Phases 1 and 2.
- P4 rule reversal on a numpy model: 500 updates per rule `0/40`, 1000 `4/40`, 2000 `40/40`. Relearning is slower than learning.
