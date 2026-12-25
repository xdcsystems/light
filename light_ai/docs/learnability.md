# Learnability Probe Results (`PR-PROBE-01..06d`)

Board measurements that decide whether the 256-neuron BioCore network can be trained at all. All runs: CoolPi RK3588, CPU FP64 backend,
in-memory copy of gen-0, `.bion` A/B slots untouched. Jobs 185-190 ran with frozen weights (`da_stdp_gate=0`, **no training**); jobs 191,
192, 194 and 196 are learning probes, see [part 6a](#learning-probe-pr-probe-06-part-6a-job-191),
[part 6b](#learning-probe-pr-probe-06-part-6b-job-192), [part 6c](#learning-probe-pr-probe-06-part-6c-job-194) and
[part 6d](#learning-probe-pr-probe-06-part-6d-job-196). Raw reports:
`probe_*.{md,json}` in the bridge `outbox` folder of each job. The probe code was merged into `feat/bio-ai` on
2026-12-25 (`4145ec6`).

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

## Learning Probe (`PR-PROBE-06`, part 6b, job 192)

Verdict **PASS** on seed 1, no stop condition. Commit `4d58090` (2026-12-25), 2608.3 s, 70.8 ms per trial, `dmesg` clean. Same setup and
seeds as 6a, 8000 pairs per rule. At pair 1000 the weight gaps and hashes match job 191 for both rules.

Pass criteria were fixed before the run:

| Criterion | Threshold | Forward | Reverse | Result |
|---|---|---|---|---|
| O1 weight direction | A up, B down; reverse opposite | A 0.890584, B 0.835450 | A 0.835201, B 0.889970 | PASS |
| O2 weight gap A - B | magnitude at least 0.03, forecast 0.059 | +0.055133 | -0.054769 | PASS |
| O3 change of response difference A - B, 95% CI | at least +0.08 / at most -0.08, CI without 0 | +0.1626 [0.1510, 0.1742] | -0.1579 [-0.1692, -0.1465] | PASS |
| O4 random dopamine sign | gap within 0.006, change within 0.04 | - | - | NOT_RUN (part 6d) |
| O5 controls, 200 pairs each | no weight changed, bit by bit | 0 changed | 0 changed | PASS |
| O6 silence, `RUNAWAY`, flags, bounds, input drift | 0, STABLE, 0, `[0.01, 4.0]`, at most 5% | all met, drift 0.018% | all met, drift 0.048% | PASS |

The O5 cells are the two controls (dopamine `0`, `da_stdp_gate=0`), not the two rules. The CI is paired: `dA` and `dB` are the changes of
each evaluation trial, `SE = sqrt(var(dA)/200 + var(dB)/200)`, CI = change +-1.96 SE.

| Rule | Pairs | Weight A | Weight B | Gap | Response A | Response B | Change of A - B, 95% CI | Largest / mean change, other 940 | Weights hash |
|---|---|---|---|---|---|---|---|---|---|
| both | 0 | 0.860000 | 0.860000 | 0 | 0.4950 | 0.4979 | 0 | 0 / 0 | `0xabc7466949134945` |
| forward | 1000 | 0.863481 | 0.856625 | +0.006856 | 0.5090 | 0.4960 | +0.0160 [0.0119, 0.0200] | 0.00557 / 0.00028 | `0x34f0b658ba9ef5bb` |
| forward | 2000 | 0.867108 | 0.853313 | +0.013795 | 0.5193 | 0.4836 | +0.0386 [0.0325, 0.0446] | 0.01055 / 0.00056 | `0x6a664af69e73491e` |
| forward | 4000 | 0.874552 | 0.846982 | +0.027570 | 0.5410 | 0.4605 | +0.0833 [0.0747, 0.0919] | 0.02176 / 0.00111 | `0xc4a98a6143fd01f8` |
| forward | 8000 | 0.890584 | 0.835450 | +0.055133 | 0.5798 | 0.4200 | +0.1626 [0.1510, 0.1742] | 0.04233 / 0.00221 | `0xe09965dec381b13d` |
| reverse | 1000 | 0.856551 | 0.863487 | -0.006936 | 0.4886 | 0.5081 | -0.0167 [-0.0206, -0.0128] | 0.00575 / 0.00028 | `0x8fbb2efb819a250f` |
| reverse | 2000 | 0.853208 | 0.867000 | -0.013792 | 0.4760 | 0.5183 | -0.0395 [-0.0455, -0.0336] | 0.01096 / 0.00056 | `0x4a5cf9902930af9c` |
| reverse | 4000 | 0.846866 | 0.874306 | -0.027439 | 0.4567 | 0.5393 | -0.0798 [-0.0879, -0.0716] | 0.02179 / 0.00111 | `0x157c7f6ecdf90f75` |
| reverse | 8000 | 0.835201 | 0.889970 | -0.054769 | 0.4155 | 0.5762 | -0.1579 [-0.1692, -0.1465] | 0.04325 / 0.00223 | `0x2507dcca2d66671d` |

- Mean weight change per trial: `3.446e-6` forward, `3.423e-6` reverse. Mean `e_ij` derived from it: `0.000689` and `0.000685`.
- Silence and `RUNAWAY` (0 / 6 / 7.5 nA, synchronous input) were checked on the final weights of both rules: 0 spikes, STABLE.
- Gates pass. Board review: REQUEST_CHANGES with one blocking defect, a stray `"` after `criteria` makes the JSON report invalid. The
  numbers are not affected, so 6b is not repeated; the fix goes into the part 6c patch.

On seed 1 the network answers the two situations differently after training, and the sign follows the reward rule. The result counts only
together with 6c (second seed) and 6d (random dopamine sign), which must show that the effect comes from the reward rule.

## Learning Probe (`PR-PROBE-06`, part 6c, job 194)

Verdict **PASS** on seed 2, no stop condition. Commit `9ffb07d` (2026-12-25), 2603.9 s, 70.7 ms per trial, `dmesg` clean. Same runs as
6b with probe master seed `0x1111111111111111`; gen-0 is the same. The comparison with 6a at pair 1000 does not apply to this seed.

| Criterion | Forward | Reverse | Result |
|---|---|---|---|
| O1 weight direction | A 0.890544, B 0.835498 | A 0.835149, B 0.889949 | PASS |
| O2 weight gap A - B | +0.055046 | -0.054800 | PASS |
| O3 change of response difference A - B, 95% CI | +0.1595 [0.1479, 0.1711] | -0.1524 [-0.1641, -0.1406] | PASS |
| O4 random dopamine sign | - | - | NOT_RUN (part 6d) |
| O5 controls, 200 pairs each | 0 changed | 0 changed | PASS |
| O6 silence, `RUNAWAY`, flags, bounds, input drift | all met, drift 0.018% | all met, drift 0.030% | PASS |

Thresholds, CI formula and the meaning of the O5 cells are the same as in 6b.

| Rule | Pairs | Weight A | Weight B | Gap | Response A | Response B | Change of A - B, 95% CI | Largest / mean change, other 940 | Weights hash |
|---|---|---|---|---|---|---|---|---|---|
| both | 0 | 0.860000 | 0.860000 | 0 | 0.5026 | 0.5126 | 0 | 0 / 0 | `0xabc7466949134945` |
| forward | 1000 | 0.863488 | 0.856646 | +0.006842 | 0.5143 | 0.5055 | +0.0188 [0.0148, 0.0228] | 0.00530 / 0.00028 | `0xfa3f0be434399b79` |
| forward | 2000 | 0.867142 | 0.853331 | +0.013811 | 0.5231 | 0.4874 | +0.0457 [0.0396, 0.0518] | 0.01070 / 0.00055 | `0x6724cce75b2d9ab6` |
| forward | 4000 | 0.874624 | 0.847038 | +0.027586 | 0.5421 | 0.4695 | +0.0826 [0.0742, 0.0910] | 0.02129 / 0.00110 | `0x296b801524133a0e` |
| forward | 8000 | 0.890544 | 0.835498 | +0.055046 | 0.5788 | 0.4293 | +0.1595 [0.1479, 0.1711] | 0.04214 / 0.00222 | `0x6462a52caec9eb60` |
| reverse | 1000 | 0.856588 | 0.863459 | -0.006871 | 0.4988 | 0.5286 | -0.0198 [-0.0241, -0.0154] | 0.00545 / 0.00027 | `0xa44eab8ac59e1121` |
| reverse | 2000 | 0.853293 | 0.867006 | -0.013713 | 0.4831 | 0.5360 | -0.0429 [-0.0491, -0.0366] | 0.01058 / 0.00055 | `0x830f0ee05363c5ef` |
| reverse | 4000 | 0.846874 | 0.874354 | -0.027480 | 0.4624 | 0.5502 | -0.0779 [-0.0864, -0.0693] | 0.02081 / 0.00109 | `0xc4d01ce6942e9bef` |
| reverse | 8000 | 0.835149 | 0.889949 | -0.054800 | 0.4248 | 0.5871 | -0.1524 [-0.1641, -0.1406] | 0.04240 / 0.00221 | `0x9b12d5e189e5bc6c` |

- Mean weight change per trial: `3.440e-6` forward, `3.425e-6` reverse. Mean `e_ij` derived from it: `0.000688` and `0.000685`.
- Silence and `RUNAWAY` (0 / 6 / 7.5 nA, synchronous input) on the final weights of both rules: 0 spikes, STABLE.
- Gates pass, board review APPROVE. The JSON defect from job 192 is fixed; the report parses.

Both seeds now meet O1, O2, O3, O5 and O6. The remaining criterion O4 is measured in part 6d.

## Learning Probe (`PR-PROBE-06`, part 6d, job 196)

Verdict **PASS** on both seeds, no stop condition. Commit `645f90c` (2026-12-25), 2542.2 s for both seeds, 70.5 ms per trial, `dmesg`
clean. Negative control: same network, inputs and 8000 pairs as the forward runs of 6b and 6c, but the dopamine sign (+0.25 or -0.25) is
drawn at random on every trial, independent of the situation. O1, O2, O3 and O5 do not apply here (`NOT_RUN`).

| Criterion | Limit | Seed 1 | Seed 2 | Result |
|---|---|---|---|---|
| O4 weight gap A - B | within 0.006 | -0.000983 | +0.000352 | PASS |
| O4 change of response difference A - B | within 0.04 | -0.0014 | +0.0024 | PASS |
| O6 silence, `RUNAWAY`, flags, bounds, input drift | as in 6b | all met, drift 0% | all met, drift 0.006% | PASS |

| Seed | Pairs | Weight A | Weight B | Gap | Response A | Response B | Change of A - B, 95% CI | Largest / mean change, other 940 | Weights hash |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0 | 0.860000 | 0.860000 | 0 | 0.4950 | 0.4979 | 0 | 0 / 0 | `0xabc7466949134945` |
| 1 | 1000 | 0.859918 | 0.859971 | -0.000053 | 0.4950 | 0.4979 | 0 | 0.00076 / 0.00002 | `0x54799c08c895c885` |
| 1 | 2000 | 0.859679 | 0.860086 | -0.000407 | 0.4950 | 0.4979 | 0 | 0.00151 / 0.00003 | `0xfc373c1ec99cf9be` |
| 1 | 4000 | 0.859391 | 0.860051 | -0.000660 | 0.4950 | 0.4988 | -0.0010 [-0.0019, -0.0000] | 0.00235 / 0.00004 | `0x9af2a784d6248918` |
| 1 | 8000 | 0.859171 | 0.860154 | -0.000983 | 0.4950 | 0.4993 | -0.0014 [-0.0026, -0.0003] | 0.00349 / 0.00006 | `0xff4654e6fa32d4ab` |
| 2 | 0 | 0.860000 | 0.860000 | 0 | 0.5026 | 0.5126 | 0 | 0 / 0 | `0xabc7466949134945` |
| 2 | 1000 | 0.860125 | 0.860192 | -0.000067 | 0.5029 | 0.5133 | -0.0005 [-0.0014, 0.0005] | 0.00082 / 0.00002 | `0x490cf47c0f90dcf3` |
| 2 | 2000 | 0.860142 | 0.860060 | +0.000081 | 0.5033 | 0.5129 | +0.0005 [-0.0005, 0.0014] | 0.00136 / 0.00003 | `0x681f6f0288acfad8` |
| 2 | 4000 | 0.860105 | 0.860018 | +0.000087 | 0.5045 | 0.5133 | +0.0012 [-0.0003, 0.0027] | 0.00289 / 0.00005 | `0x1504c5403e6c3acd` |
| 2 | 8000 | 0.860306 | 0.859954 | +0.000352 | 0.5062 | 0.5138 | +0.0024 [0.0004, 0.0044] | 0.00281 / 0.00006 | `0x143acf8817bfb1c7` |

- Dopamine signs, plus / minus: seed 1 A 3901 / 4099, B 4033 / 3967; seed 2 A 4047 / 3953, B 3992 / 4008.
- Both final intervals exclude zero, with opposite signs. The shift is 67 to 114 times smaller than in the forward runs and follows the
  small random drift of the weights; the interval is reported only and is not part of O4.
- Silence and `RUNAWAY` (0 / 6 / 7.5 nA, synchronous input) on the final weights of both seeds: 0 spikes, STABLE.
- One clang-tidy autofix round, no logic change. Gates pass, board review APPROVE.

### Conclusion of `PR-PROBE-06`

O1-O6 are met on both seeds. When the dopamine sign depends on the situation, the network learns to answer the two situations
differently; when the sign is random, it does not. The effect therefore comes from the reward rule, not from the input or from drift.
See the limits below for what this does not show.

## Decisions (2026-12-24)

- **Variant V is the reference configuration.** `g_axial = 1.0` stays a probe-only CPU setting; production default is still `0.25`.
- Variant G is the fallback; no further measurements planned.
- `P4` uses the situational-context procedure from `PR-PROBE-04`.
- The learning probe `PR-PROBE-06` is approved for CPU only, on a copy of the network, Variant V. No other training.

## Limits of These Results

- Mali parity, soak and the 300K cortex were not tested with synaptic decay or `g_axial = 1.0`.
- `P4` receives ready-made situation features; it does not show that the spiking network can produce them.
- `RUNAWAY` uses synchronous input without OU noise, so it covers neither the async input of Variant V nor the noise of Variant G.
- Jobs 185-190 used frozen weights. The learning result covers one gen-0 network and two probe seeds (jobs 191, 192, 194, 196).
- The reward sign in jobs 191, 192 and 194 is set by the situation, in job 196 at random, never by the answer of the network. This is
  not yet reward learning.
- The largest change of a non-target weight (0.043) exceeds the mean change of the target weights (0.025..0.031).

## Estimates for Training (x86 with frozen weights unless noted)

- With core constants (rate `0.02`, dopamine `<= 0.25`) a weight moves by about `4e-6` per 20 ms trial. Job 191 measured `3.4e-6..3.5e-6`.
- With half of the inputs active, the group is silent at `w <= 0.70`, so there is nothing to reinforce; 0.86 is the planned start.
- `target_ticks = 60000` (3 s of network time) in `phase1_retina.ini` and `phase2_curator.ini` would move a weight by only
  `0.0003..0.002`, while `P2` resolves a shift of `0.04`. Revisit these durations before Phases 1 and 2.
- P4 rule reversal on a numpy model: 500 updates per rule `0/40`, 1000 `4/40`, 2000 `40/40`. Relearning is slower than learning.
- `PR-FIX-06c` changes how the CPU backend handles `e_ij`. Checked on x86 (not on the board) with the probe branch merged on top of
  `edb7899`: parts 6a and 6d at 1000 pairs give the same weight hashes as before, so the results above still hold.
- Repeated on the board on 2026-12-25, commit `d230b81` (same tree as merge `4145ec6`), 1000 pairs per rule, both PASS, `dmesg` clean.
  Part 6a (455.6 s, 70.6 ms per trial): gap `+0.006856` / `-0.006936`, hashes `0x34f0b658ba9ef5bb` / `0x8fbb2efb819a250f`, the same as
  job 191. Part 6d (399.1 s): gap `-0.000053` on seed 1 (hash `0x54799c08c895c885`) and `-0.000067` on seed 2
  (hash `0x490cf47c0f90dcf3`).
