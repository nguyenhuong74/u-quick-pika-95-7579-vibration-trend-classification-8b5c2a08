# Vibration Trend Classification and Onset Estimation

Owner: nguyenhuong74
Repo: u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08
Referral code: 6nfavmbn

## Description

A deterministic, standard-library-only Python classifier for make.fun
competition `u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08`.

Given one vibration-amplitude series (timestamps in elapsed days, values
in positive amplitude units), the entry classifies the trend and, when a
change is found, estimates its onset time:

- `sustained_rise` — the amplitude keeps climbing after onset.
- `step_stable` — the amplitude jumps to a new stable level.
- `spike_recovery` — a multi-reading, multi-day elevation that recovers
  fully or mostly toward the earlier baseline.
- `no_change` — no confirmed change (drift, restart transients, glitches
  and recurring operating levels do not count).
- `insufficient_data` — too few active readings, too short an active
  span, an unconfirmed late departure (rule C), or a departure that
  fails the confirmation requirements.

The classifier works in log-amplitude space. It separates active
readings from low inactive floor readings (largest multiplicative gap
in the lower values), removes single-reading glitches (a reading that
deviates from both neighbours while they agree), scans for a departure
from the early baseline with time-binned envelope tests, and classifies
the post-onset shape with binned mid/late levels, a spike run test, and
a rise-vs-step distribution comparison. Onsets are placed at the
midpoint between the readings bracketing the departure, so an onset
inside a sampling gap lands in the gap. Output is deterministic:
the same input always produces byte-identical output.

## Run

```bash
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

`main.py` reads every `.in` file in `MAKEFUN_INPUT_DIR` (default
`/input`), each a single UTF-8 JSON line with `timestamps` and `values`,
and writes one UTF-8 JSON line per file to the matching `.out` file in
`MAKEFUN_OUTPUT_DIR` (default `/output`) with the same stem, containing
`label` and `onset_time`.

Requires Python 3.13, standard library only. No network access, no
randomness, no clock. A 30,000-reading series runs in ~0.2 s, well
under the 1.2 s per-case limit.

## Verification

- All 8 public dev examples pass (correct label, onset within 4 days
  of the reference).
- 20/20 hand-built synthetic cases pass (linear/accelerating/two-stage
  rises, steps with ramps/gaps/overshoot, spikes with full and mostly
  recovery, no-change with drift/transients/glitches/floor gaps,
  insufficient-data rules A/B/C).
- Multi-seed sweeps: 90/90 (seeds 200–209) and 44/45 (seeds 100–104;
  the one miss is an adversarial strict day-parity two-levels series
  whose sampling phase drifts systematically — block-style levels as in
  the dev examples pass 5/5).
- Determinism verified: two runs over all dev examples produce
  byte-identical outputs.

## License

MIT — see `LICENSE`.
