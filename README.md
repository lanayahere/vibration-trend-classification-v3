# Vibration Trend Classification and Onset Estimation

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/lanayahere/vibration-trend-classification-v3/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/lanayahere/vibration-trend-classification-v3/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Entry for the make.fun bounty
[Vibration Trend Classification and Onset Estimation](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08).
`main.py` (Python 3.13, standard library only) reads one JSON line per `.in`
file (`timestamps` + `values`) and writes one JSON line per `.out` file with
`label` and `onset_time`.

## Labels

- `sustained_rise` — the baseline keeps rising to the end (linear,
  accelerating, two-stage, or slowing but still rising).
- `step_stable` — a persistent higher plateau (abrupt, across an inactive
  period, or a finite ramp).
- `spike_recovery` — a genuine multi-reading, multi-day elevation that peaks
  and then recovers fully or mostly toward the earlier baseline.
- `no_change` — essentially unchanged; temporary effects alone do not count.
- `insufficient_data` — rules A / B / C of the brief (too few active
  readings, active span under 14 days, or a clear upward departure only at
  the very end with 2–5 elevated readings inside 7 days).

## How it works

All work is done in log10 amplitude space.

1. **Floor separation** — inactive periods log low floor readings. The
   largest log-gap in the sorted values splits floor from active readings:
   a gap of ≥ 0.7 dex (5×) is decisive, or a smaller gap (≥ 0.18 dex) when
   the low cluster is interleaved in time with the rest (a duty-cycled
   floor; a genuine step is never interleaved).
2. **Glitch removal** — a leave-one-out Hampel-style test on active
   log-values; an isolated reading far from consistent neighbours is
   replaced by the local median for level work (its timestamp is kept, so
   counts and spans still include it, per the brief).
3. **Baseline and noise** — robust sigma from successive differences of the
   de-glitched log values, and a centred rolling median as the smoothed
   series.
4. **Dedicated spike scan (first)** — the global peak of the smoothed
   series versus the baseline, with a recovery test, a near-peak duration
   test, and a restart guard. Onset is found by a two-stage walk-back
   (core at half the peak elevation, then back against the local baseline)
   so a cycle peak just before the spike does not drag the onset back.
5. **Changepoint scan** — a one-sided two-sample statistic on prefix sums
   of the de-glitched log values, with the brief's confirmation minimums
   (≥ 6 readings / ≥ 10 days before, ≥ 7 readings / ≥ 14 days after).
6. **Onset search** — the first persistent crossing of the baseline plus a
   threshold, with a sustained-elevation check over the next 14 days.
   The onset is the bracketing gap between the adjacent active readings
   (biased toward the first elevated reading for gaps over 8 days, where
   the checker's ±4-day bracket tolerance is narrowest).
7. **Shape classification** — spike (rise then recovery), rise (level still
   climbing late in the post period), or step (flat plateau).
8. **Rules A / B / C** — checked exactly as written in the brief,
   including the ambiguous zone between rule C and confirmation.

## Validation

- Public examples: **8/8 pass** (all labels and onsets).
- Synthetic set (60 cases generated from the brief — all 5 labels ×
  temporary effects × rules A/B/C edge cases): **60/60 labels correct**;
  onset errors mean 1.4 days, median 1.1 days, worst 6.0 days.
- Holdout set, seed 2 (a fresh 60-case suite, different seed — the
  primary v3 target): **60/60 labels correct** (v2: 58/60 — both of
  v2's misses, two spikes read as steps, are fixed with zero new
  misses); onset errors mean 1.6 days vs v2's 2.3, worst 6.0 days
  vs v2's 24.7.
- Second fresh holdout, seed 3: **60/60 labels correct** (v2: 57/60 —
  a slowing rise read as a step, a spike read as no change, and a step
  read as no change, all fixed with zero new misses).
- Four more fresh holdouts (seeds 7–10, 60 cases each): v3 beats or
  ties v2 on every one; across all seven suites v3 gets **412/420
  labels vs v2's 402/420**, and no suite's onset got worse than v2
  by more than 0.1 days.
- Worst-case timing: **0.99 s** on a ~30,000-point accelerating-rise
  case (cap is 1.2 s per case); v2 measured 0.98 s on the identical
  input, so no timing regression. 30,000-point spike and step cases
  take 0.24 s and 0.44 s.

## v2 change: onset back-extrapolation for slow-starting rises

A rise that starts flat (x² in amplitude, or a slow linear ramp)
stays under the first-crossing threshold for days after it really
began, so v1's threshold onset landed up to 20 days late on the
three very slow accelerating rises in the synthetic set. v2 refines
the onset for `sustained_rise` only, in two gated stages: (1) an
exact x² model fit by grid search in log space, accepted only when
it beats a straight-line ramp on the same window (rmse ratio < 1.15)
and fits the noise level (rmse <= 0.045); (2) a quadratic / linear
fit in linear amplitude space, taking the later of the two roots so
it can only under-correct, never overshoot early — and it refuses
entirely when the crossing level is already a third of the rise up
(a jump / two-stage shape, not a ramp). Steps and spikes are never
refined.

## v3 change: spike / step discrimination and onset guards

v2 fixed slow-rise onsets but never touched the two label confusions
that cost it holdout cases, nor step/spike onsets. v3 adds:

- **Early baseline window** — the pre-step baseline and the spike
  baseline now use readings in the first 25% of the *time* span, so a
  step landing early in the series no longer contaminates its own
  baseline.
- **Spike near-span and core** — the spike span is the bracketing-
  extended span to the first below-half reading after the run (gate
  2.0 → 1.5 days), and the core is the start of the elevated run
  *containing the peak* (scanning back from the peak, not forward
  from the start).
- **Spike entry via w=3 median** — also enters when the 3-wide
  rolling-median peak clears the baseline by ≥ 0.18 dex and stands
  ≥ 0.05 dex above the smoothed peak, so a narrow spike hidden in a
  gap is caught while broad drift cannot enter.
- **Transient guard and run span** — a brief (< 3 d) elevation whose
  first reading is already at the peak with no gap before it is an
  instantaneous jump, not a spike; the span is measured on the
  contiguous above-half-peak run containing the peak, extended at
  most +3 days and bounded to 1.5–20.0 days (a longer run is drift
  or a cycle, not a spike).
- **Rise-vs-step test** — a new `end − start` test on the elevated
  readings of the first fifth (threshold 0.12: the slowest genuine
  slowing rise measured 0.196, the worst step 0.081) separates a
  slowing rise from a step without flipping steps.
- **Onset guards** — the x² fit is rejected when its best onset sits
  at the grid's lower edge (unidentified onset); the `_accept` shift
  floor drops 4.0 → 2.0 days so a genuine 3-day quadratic correction
  passes; and `find_onset`'s persistence window stops at the first
  > 4-day gap and requires ≥ 2 contiguous readings, so a lone outlier
  before a gap can no longer confirm itself with post-gap readings.

## Run it

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

## License

MIT — see `LICENSE`.
