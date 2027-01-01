<!-- SPDX-License-Identifier: MIT -->
# Cross-route evaluation inputs, format v1

`training_harness --eval-cross-route <manifest> --readout-fc-config <ini>` runs one genome,
read-only, on four lessons built from the same clips: `full_av`, `audio_probe`, `vision_probe`
and `spatial_probe`. This document specifies its input files and the tool that writes and checks
them, `scripts/build_cross_route_manifest.py`.

| File | Written as | Parsed by |
| --- | --- | --- |
| Manifest `cross_route_eval` v1 | `cross_route_manifest.txt` | `tools/training_cross_route_runner.hpp` |
| Slot map `lesson_v2_map` | `lesson_v2_slot_map.txt` | `include/training/lesson_v2_map.hpp` |
| Readout gates | `readout_fc.ini` | `tools/training_cross_route_runner.hpp` |
| Genome `.bion` v15 | input, never written | `include/core/bion_format.hpp` |

The C++ headers are the authority. Everything the tool accepts passes the input checks of the
runner; section 6 lists where the tool is stricter.

## 1. Common rules

These hold for the manifest and the slot map.

- ASCII bytes `0x21` to `0x7E` and LF only: no spaces, no `#`, no CR, no empty line. The last
  byte is LF. Size from 1 to 262144 bytes.
- One record per line, fields separated by commas. The order of the records is fixed.
- Unsigned integers are decimal without sign and without leading zeros.
- Decimals are an unsigned integer, optionally followed by a point and 1 to 9 digits. There is no
  sign and no exponent. The finest step is 1e-9.
- The last record is `E,<record_count>,<crc32c>`. `record_count` is the number of records before
  it. `crc32c` covers every byte before the `E` and has 8 lower case hex digits. Nothing follows.
- CRC32C is the Castagnoli CRC of RFC 3720: reflected polynomial `0x82F63B78`, initial value and
  final XOR `0xFFFFFFFF`. The CRC of `123456789` is `e3069283`, of no bytes `00000000`.

## 2. Manifest

| Order | Record | Rule |
| --- | --- | --- |
| 1 | `X,version,1` | |
| 2 | `X,genome,<path>` | `.bion` v15, 256 bytes to 64 MiB |
| 3 | `X,slot_map,<path>,<sha256>` | SHA-256 of the raw bytes, 64 lower case hex digits |
| 4 | `I,v2_it,<na>` `I,a1_aud,<na>` `I,par_att,<na>` | stimulus current in (0, 14] nA |
| 5 | 13 `H` records | section 2.1 |
| 6 | `R,<class_id>,<neuron>` | section 2.2 |
| 7 | `B,<neuron>,<bias_na>` | optional; neuron below 208, used once; bias in [0, 8) nA |
| 8 | `C` and `D` records | section 2.3 |
| 9 | `E,<record_count>,<crc32c>` | section 1 |

**Paths.** A relative path starts at the directory of the manifest; an absolute path is used as it
is. `..` is allowed and may leave the directory of the manifest. The tool opens a path component by
component and refuses a symlink in any of them, so `..` always means the real parent directory. The
build writes relative paths.

### 2.1 Header

The records come in this order, as in Lesson v1.

| Record | Range |
| --- | --- |
| `H,format,<u32>` | 1 |
| `H,lesson_seq,<u32>` | at least 1 |
| `H,phase,<u32>` | 1 or 2 |
| `H,base_generation,<u64>` | any; not compared with the generation inside the genome |
| `H,base_sha256,<hex>` | SHA-256 of the raw genome file, 64 lower case hex digits |
| `H,base_crc32c,<hex>` | CRC32C of the raw genome file, 8 lower case hex digits |
| `H,seed,<u64>` | any |
| `H,da_abs_q16,<u32>` | at most 16384 |
| `H,margin_spikes,<u32>` | 1 to 10000 |
| `H,stim_ticks,<u32>` | at least 10 |
| `H,resp_begin,<u32>` | at least `stim_ticks` |
| `H,resp_end,<u32>` | above `resp_begin` |
| `H,trial_ticks,<u32>` | at least `resp_end` + 10 |

All four tick counts are multiples of 10 and at most 1000000.

### 2.2 Readout

- 2 to 8 classes, numbered from 0 without gaps, each with at least one neuron.
- A neuron is below 208 and used once.
- A neuron lies outside the sensory slices `[24, 44)`, `[44, 60)` and `[92, 108)` as a whole, whether
  the slot map binds it or not.

Every readout neuron also needs a direct synapse from a neuron that `full_av` stimulates. This depends
on the genome. Only the runner checks it.

### 2.3 Clips

A clip is `C,<clip_id>,<class_id>,<positive|contrastive>` followed by three records
`D,<v2_it|a1_aud|par_att>,<64 hex digits>`, one per modality. The tool writes them in the order
`v2_it`, `a1_aud`, `par_att`; any order is accepted.

- 1000 clips at most, and at least one for every class.
- `clip_id` is a `u32` and unique.
- The code is an SDR of 256 bits: four words of 16 lower case hex digits. The word with the bits 0
  to 63 comes first, and the digits of a word start at its high end. Bits 0 and 127 alone are
  `0000000000000001` `8000000000000000` `0000000000000000` `0000000000000000`.
- An SDR has at least one active bit, and at least one of its active bits has a slot in the slot map.
  Otherwise the probe route of that modality would have no stimulus, and the runner refuses the set.
- The runner renders the clips as Lesson v1 texts of at most 262144 bytes. The longest is `full_av`,
  with one record per clip and bound active bit, so a manifest within its own limit can still be too
  large. The tool computes the exact size.

## 3. Slot map

```text
H,version,2
H,seed,<u64>
M,<v2_it|a1_aud|par_att>,<slot_id>,<neuron_id>
E,<record_count>,<crc32c>
```

A slot id is the index of an SDR bit of its modality. There are 1 to 52 `M` records in any order, and
`record_count` is 2 plus their number.

| Modality | Neurons | Capacity |
| --- | --- | --- |
| `v2_it` | `[24, 44)` | 20 |
| `a1_aud` | `[44, 60)` | 16 |
| `par_att` | `[92, 108)` | 16 |

`slot_id` is below 4096. A pair of modality and slot, and a neuron, occur once.

### 3.1 Data-driven map

`build --build-slot-map` chooses the slots from the clips, for each modality on its own.

1. For a bit `b` and a class `c`, `p(b, c)` is the share of the clips of class `c` in which `b` is
   active. Positive and contrastive clips both count under their `class_id`.
2. The score of `b` is the variance of `p(b, c)` over the classes: the mean of the squares minus the
   square of the mean, every class with the same weight. It is computed in exact fractions.
3. The active bits are ranked by score, highest first; then by the number of clips with the bit,
   highest first; then by index, lowest first.
4. The best bits are taken up to the capacity of the slice. A bit that is never active is not taken.
5. If a clip is left without a slot, a greedy cover comes first: the bit active in most of the clips
   still without a slot, ties by rank, until every clip has one. The ranking fills the rest.
   If the cover needs more slots than the slice has, the build fails.
6. The slots in ascending order get the neurons of the slice in ascending order. `H,seed` is 0,
   because nothing is drawn at random.

## 4. Readout INI

```ini
[readout_fc]
min_confidence = 0.5
min_margin = 0.5
max_consecutive_same = 0
reject_on_self_voice = 1
```

ASCII and LF only, with a trailing LF and at most 65536 bytes. One section header, which comes first,
then each of the four keys once, in any order. Around `=` there is at most one space on each side.
Empty lines are allowed. Comments, other sections and other keys are not.

| Key | Rule |
| --- | --- |
| `min_confidence` | decimal, from 1 / number of classes to 1 |
| `min_margin` | decimal, at least 0, in spikes per neuron over the response window |
| `max_consecutive_same` | `u32`; 0 switches the warning off |
| `reject_on_self_voice` | 0 or 1 |

The runner stores `min_confidence` as an IEEE-754 float32 and compares that value with
1 / number of classes in double. So `0.333333333` is valid for 3 classes, although it is below 1/3.

## 5. Response window

The activity of a neuron is its number of spikes in `[resp_begin, resp_end)`. One window serves all
four routes.

- It must cover the delays of `full_av` and of the single-modality probes. A probe drives the readout
  with fewer inputs and answers later. In one synthetic genome `full_av` answered in ticks 40 to 59
  and the probes in ticks 60 to 79: a window that fits one of them is empty for the other.
- A recall of 0 on a probe route can come from timing alone. Check the window before the training.
- The tool warns, and still succeeds, when the window is shorter than 20 ticks, or when it opens at
  `stim_ticks` and is shorter than 30 ticks. The warning goes to stderr and to `warnings` in the
  summary, with the code `narrow_response_window`. No warning does not mean that the window fits:
  that depends on the genome.

## 6. Where the tool is stricter than the runner

| Input | Runner | Tool |
| --- | --- | --- |
| Repeated `clip_id` | accepted | refused |
| `H,lesson_seq` above 4294967295 | accepted (`u64`) | refused |
| `min_confidence` above 1 that rounds to 1 as float32 | accepted | refused |
| `reject_on_self_voice` with leading zeros | accepted | refused |
| INI with a repeated section header, comments, CRLF, tabs, `:` or without a trailing LF | accepted | refused |
| Symlink in a path | refused only as the last component of the manifest or slot map path | refused |

## 7. Tool

```bash
python3 scripts/build_cross_route_manifest.py build --dataset dataset.json --genome genome.bion \
    --build-slot-map --out-dir out
python3 scripts/build_cross_route_manifest.py validate --manifest out/cross_route_manifest.txt \
    --readout-fc-config out/readout_fc.ini
```

`--slot-map <path>` instead of `--build-slot-map` checks an existing map and refers to it. The tool
needs Python 3.9 on Linux and only the standard library.

### 7.1 Dataset

```json
{
  "schema": "cross_route_dataset_v1",
  "lesson": {
    "lesson_seq": 1, "phase": 2, "base_generation": 7, "seed": 1, "da_abs_q16": 16384, "margin_spikes": 1,
    "stim_ticks": 40, "resp_begin": 40, "resp_end": 120, "trial_ticks": 300
  },
  "currents_na": { "v2_it": 14, "a1_aud": 14, "par_att": 13.5 },
  "readout_groups": [[150, 151], [152, 153]],
  "biases": [{ "neuron": 200, "bias_na": 0.5 }],
  "readout_fc": {
    "min_confidence": 0.5, "min_margin": 0.5, "max_consecutive_same": 0, "reject_on_self_voice": true
  },
  "clips": [
    {
      "clip_id": 100, "class_id": 0, "kind": "positive",
      "sdr": { "v2_it": "<64 hex digits>", "a1_aud": "<64 hex digits>", "par_att": "<64 hex digits>" }
    }
  ]
}
```

The position of a group in `readout_groups` is its class. Only `biases` may be left out. Repeated and
unknown keys, `NaN` and `Infinity` are refused. Currents, biases, `min_confidence` and `min_margin` are
rounded to the step of 1e-9, half up; the value must be in range before and after. The tool computes
`H,base_sha256` and `H,base_crc32c` from the genome.

### 7.2 Writing

- `--out-dir` must exist. Nothing is written outside it.
- An output that would replace an input is refused, hard links included.
- All files are checked in memory first. Each one is then written to a temporary file in `--out-dir`
  and synced; only after that are they renamed into place, the manifest last. On an error the temporary
  files are removed. If the process is killed between two renames, an older manifest in the directory
  can face a newer slot map or INI. A changed slot map fails its SHA-256 check; the INI has no such
  check, so run the build again.
- The written files are then validated again. If this fails, they are removed.
- `validate` opens files for reading only.

### 7.3 Summary and exit codes

Both commands print a JSON summary to stdout, with these fields for every modality:

| Field | Meaning |
| --- | --- |
| `selected_slots` | slots of the modality in the map |
| `unused_slot_capacity` | capacity of the slice minus `selected_slots` |
| `active_bit_coverage` | share of the active bits, summed over the clips, that have a slot |
| `unbound_active_bit_skips` | active bits, summed over the clips, without a slot |
| `coverage_forced_slots` | `--build-slot-map` only: slots that step 5 of section 3.1 put in place of better ranked ones |

`unbound_active_bit_skips` equals `unbound_slots` of the probe route of that modality in the report of
the runner; the sum over the modalities equals `unbound_slots` of `full_av`.

| Code | Meaning |
| --- | --- |
| 0 | success, with or without warnings |
| 1 | invalid input: a broken rule, a symlink, or a file named in the manifest that cannot be read |
| 2 | bad command line, an output that cannot be placed, or an I/O error on a file of the command line |
