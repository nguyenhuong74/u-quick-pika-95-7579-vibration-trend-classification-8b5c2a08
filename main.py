#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} per .in file in
MAKEFUN_INPUT_DIR (default /input) and writes one JSON line
{"label": ..., "onset_time": ...} per matching .out file in
MAKEFUN_OUTPUT_DIR (default /output).

Method (all in log-amplitude space, where level shifts are multiplicative):
  1. Separate low "inactive floor" readings from active readings.
  2. Drop isolated sensor glitches (kept for the rule A/B counts and spans).
  3. Rules A / B: too few active readings, or too short an active span, is
     insufficient_data regardless of shape.
  4. Scan for the first sustained upward departure with a
     windowed-median changepoint scan: the median of the last 21 days
     before each reading versus the median of the first 5 readings
     after it.  Time windows average out recurring operating levels,
     cycles and single glitches; a candidate must persist (step/rise)
     or form a multi-reading, multi-day elevated run (spike), so
     brief restart transients are skipped.
  5. Classify the departure as sustained_rise / step_stable /
     spike_recovery from the post-onset levels and slope, subject to the
     confirmation counts/spans in the brief.
  6. Rule C: a clear upward departure only at the very end, with 2-5
     elevated active readings and a tail shorter than 7 days, is
     insufficient_data (a decaying restart transient, a return to an
     earlier high regime, or a lone glitch does not trigger it).
  7. Otherwise no_change.

Deterministic (no randomness, no wall-clock use) and standard library only.
"""

import json
import math
import os
import sys

LABEL_RISE = "sustained_rise"
LABEL_STEP = "step_stable"
LABEL_SPIKE = "spike_recovery"
LABEL_NONE = "no_change"
LABEL_INSUF = "insufficient_data"


def median(xs):
    """Median of a non-empty sequence of numbers."""
    s = sorted(xs)
    n = len(s)
    mid = n // 2
    if n % 2:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def mad_sigma(xs, centre):
    """Robust sigma (1.4826 * MAD) of xs around centre; 0.0 if degenerate."""
    if not xs:
        return 0.0
    dev = sorted(abs(x - centre) for x in xs)
    n = len(dev)
    mid = n // 2
    mad = dev[mid] if n % 2 else 0.5 * (dev[mid - 1] + dev[mid])
    return 1.4826 * mad


def active_mask(values, times):
    """True for active readings, False for low inactive-floor readings.

    Inactive periods log readings clustered tightly at a very low floor,
    far below the active baseline.  Find the largest multiplicative gap
    between consecutive sorted values in the lower 80%: a real floor is
    separated from the active level by such a gap, while a smooth rise
    or a step has only small gaps.  A split is accepted only when the
    lower cluster's median is well below the upper cluster's median
    (ratio < 0.2), or moderately below (ratio < 0.35) with the lower
    readings interspersed in time among the upper ones -- which a
    pre-step baseline, confined to a single leading block, is not.
    The split threshold is the geometric mean of the two values
    bracketing the gap.
    """
    n = len(values)
    if n == 0:
        return []
    sv = sorted(values)
    best_k = None
    best_gap = 1.0
    for k in range(2, max(3, int(0.8 * n))):
        if sv[k - 1] <= 0.0:
            continue
        gap = sv[k] / sv[k - 1]
        if gap > best_gap:
            best_gap = gap
            best_k = k
    if best_k is None or best_gap <= 1.4:
        return [True] * n
    lower = sv[:best_k]
    upper = sv[best_k:]
    ratio = median(lower) / median(upper)
    if ratio >= 0.35:
        return [True] * n
    if ratio >= 0.2:
        # Interspersed? A floor alternates with active readings through
        # the series; a step's lower block does not.
        lo_max = lower[-1]
        lt = [t for t, v in zip(times, values) if v <= lo_max]
        ut = [t for t, v in zip(times, values) if v > lo_max]
        if not lt or not ut:
            return [True] * n
        if max(lt) <= min(ut) or min(lt) >= max(ut):
            return [True] * n
    thr = math.sqrt(lower[-1] * upper[0])
    return [v > thr for v in values]


def glitch_mask(times, logv):
    """True for isolated sensor glitches among active readings.

    A glitch deviates far (in log space) from BOTH immediate
    neighbours, which agree with each other -- so a genuine step
    (whose following readings stay elevated), a ramp, and a short
    multi-reading spike (whose neighbours are elevated like it) are
    never marked glitches.  A pair of adjacent glitches survives the
    test, but window medians are robust to it.
    """
    n = len(logv)
    bad = [False] * n
    if n < 3:
        return bad
    thr = 0.6  # ~1.8x in amplitude
    for i in range(1, n - 1):
        if abs(logv[i] - logv[i - 1]) > thr \
                and abs(logv[i] - logv[i + 1]) > thr \
                and abs(logv[i - 1] - logv[i + 1]) < thr * 0.5:
            bad[i] = True
    return bad


def rolling_median(vals, win=5):
    """Centred rolling median with a small odd window (edges shrink)."""
    n = len(vals)
    half = win // 2
    out = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out.append(median(vals[lo:hi]))
    return out


def time_bins(times, logv, width):
    """Median log value per time bin; returns (bin_time, bin_value)."""
    if not times or width <= 0:
        return [], []
    t0 = times[0]
    buckets = {}
    for t, y in zip(times, logv):
        k = int((t - t0) // width)
        buckets.setdefault(k, []).append(y)
    keys = sorted(buckets)
    bt = [t0 + (k + 0.5) * width for k in keys]
    bv = [median(buckets[k]) for k in keys]
    return bt, bv


SCAN_DIFF = 0.15   # log units (~16%) a post window must clear the pre level
SPIKE_DIFF = 0.25   # log units a spike-like elevation must clear it by


def scan_departure(times, logv):
    """Windowed-median changepoint scan.

    The baseline level is the median of the readings in the first 30%
    of the time span -- a long, stable reference that recurring
    operating levels (which arrive in multi-day blocks) cannot swing,
    unlike a short trailing window.  For each reading time tau with
    enough history (>=6 readings spanning >=10 days before it):

    * step/rise: the median of the first 7 readings at/after tau
      clears the baseline by SCAN_DIFF and the time-binned medians
      of the rest of the series (from a week after tau on) stay
      elevated;
    * spike: the median of the first 3 readings clears it by
      SPIKE_DIFF and a run of >=2 readings above the threshold spans
      >=1.5 days.

    Brief restart transients fail both (their run is too short, and
    the level 7-21 days later is back at baseline), as do short cycle
    phases.  Returns (tau_index, baseline_level) or (None, None).
    """
    n = len(times)
    if n < 10:
        return None, None
    t_end = times[0] + 0.30 * (times[-1] - times[0])
    early = [y for t, y in zip(times, logv) if t <= t_end]
    # 40th percentile: transients and cycle peaks only push values up,
    # so the lower part of the early distribution is the baseline.
    l_base = _quantile(sorted(early), 0.40) if early else logv[0]
    # Binned series, once: bin medians give the pre-tau upper envelope
    # cheaply (a transient lifts at most its own bin's median).
    bwidth = max(3.0, (times[-1] - times[0]) / 300.0)
    bt, bv = time_bins(times, logv, bwidth)

    def envelope(tau, q):
        vals = [v for b, v in zip(bt, bv) if b < tau]
        if len(vals) < 5:
            return l_base
        return _quantile(sorted(vals), q)

    left = 0  # two-pointer start of the 21-day pre window
    for i in range(n):
        tau = times[i]
        while times[left] < tau - 21.0:
            left += 1
        pre_count = i - left
        if pre_count < 6:
            pre_lo = max(0, i - 10)
            pre_count = i - pre_lo
            pre_start = times[pre_lo] if pre_count else tau
        else:
            pre_start = times[left]
        # Detection needs a settled baseline: at least 18 days of
        # history before tau.  With a shorter history, recurring
        # operating levels (whose sampled parity drifts with the
        # irregular sampling) can look like a persistent step.
        if pre_count < 6 or tau - pre_start < 18.0:
            continue
        thr = l_base + SCAN_DIFF
        # Step / rise, judged on the first 7 readings after tau.
        post7 = [logv[j] for j in range(i, min(n, i + 7))]
        if len(post7) >= 4 and median(post7) - l_base > SCAN_DIFF:
            # Still elevated for the rest of the series: time-binned
            # medians (bins average out recurring operating levels)
            # from a week after tau on must clear the upper envelope
            # of everything before tau (75th percentile) by a margin,
            # so a run of the recurring high operating level fails.
            lt = [times[j] for j in range(i, n) if times[j] - tau >= 7.0]
            ly = [logv[j] for j in range(i, n) if times[j] - tau >= 7.0]
            if len(ly) >= 3:
                bw = max(3.0, (lt[-1] - lt[0]) / 10.0) if len(lt) > 1 else 3.0
                _, lbv = time_bins(lt, ly, bw)
                env = envelope(tau, 0.75)
                # The old baseline must have gone away: if a large
                # share of the readings from a week after tau on are
                # still down at the old level, the "step" is just the
                # recurring high operating level sampled more often.
                near = sum(1 for v in ly if v < l_base + 0.05)
                if len(lbv) >= 2 and median(lbv) > env + 0.05 \
                        and near < 0.30 * len(ly):
                    return i, l_base
        # Spike, judged on the first 3 readings after tau: they must
        # clear the upper envelope of everything before tau (a run of
        # the recurring high operating level does not), not just the
        # baseline median.
        post3 = [logv[j] for j in range(i, min(n, i + 3))]
        if len(post3) >= 3 and median(post3) - l_base > SPIKE_DIFF:
            env = envelope(tau, 0.90)
            if median(post3) - env <= SCAN_DIFF:
                continue
            k = i
            run_first = None
            run_last = None
            run = 0
            while k < n and logv[k] > thr:
                run += 1
                if run_first is None:
                    run_first = times[k]
                run_last = times[k]
                k += 1
            if run >= 2 and run_last is not None \
                    and run_first is not None \
                    and run_last - run_first >= 1.5:
                return i, l_base
    return None, None


def _quantile(sorted_xs, q):
    """Quantile of an already-sorted sequence (linear interpolation)."""
    n = len(sorted_xs)
    if n == 0:
        return 0.0
    if n == 1:
        return sorted_xs[0]
    pos = q * (n - 1)
    lo = int(pos)
    frac = pos - lo
    if lo + 1 >= n:
        return sorted_xs[-1]
    return sorted_xs[lo] * (1.0 - frac) + sorted_xs[lo + 1] * frac


def sustained_start(times, logv, idx, l_pre):
    """First index at/after idx whose next 3 readings are jointly
    elevated (median above l_pre + SCAN_DIFF).  A lone cycle peak at
    the scan's first hit does not move the onset; the sustained run
    does.  Falls back to idx when no such run exists."""
    n = len(times)
    for j in range(idx, n):
        win = logv[j:j + 3]
        if len(win) >= 2 and median(win) > l_pre + SCAN_DIFF:
            return j
    return idx


def final_onset(times, logv, scan_idx, l_base):
    """Onset of a step/rise from the upper envelope of the pre-scan
    history: the first index at/after the scan hit whose next 5
    readings are jointly above (90th percentile of the pre-scan raw
    readings) + SCAN_DIFF.  A multi-day block of the upper operating
    level (which the loose scan can mistake for a departure) never
    clears that envelope jointly for 5 readings, while the genuine
    departure does; the onset is the midpoint with the previous
    reading.  Falls back to the scan index when nothing clears it."""
    n = len(times)
    pre = [logv[j] for j in range(scan_idx)]
    if len(pre) >= 5:
        env = _quantile(sorted(pre), 0.90) + SCAN_DIFF
    else:
        env = l_base + SCAN_DIFF
    for s in range(scan_idx, n):
        win = logv[s:s + 5]
        if len(win) >= 4 and median(win) > env:
            return onset_from_index(times, s)
    return onset_from_index(times, scan_idx)


def onset_from_index(times, idx):
    """Onset = midpoint between the reading before the departure index
    and the departure reading itself (so an onset inside a gap lands
    in the gap)."""
    if idx <= 0:
        return times[0]
    return 0.5 * (times[idx - 1] + times[idx])


def classify_change(times, logv, smooth, onset, level, delta, width):
    """Classify a departure found at `onset` (a time, not an index).

    Returns (label, onset_time).  A decaying restart transient is not
    a change at all (no_change), a change that fails the confirmation
    counts/spans is unconfirmed (insufficient_data), and the rest are
    classified by their post-onset shape.
    """
    n = len(times)
    pre = [i for i in range(n) if times[i] < onset]
    post = [i for i in range(n) if times[i] >= onset]
    if not post:
        return LABEL_NONE, None
    post_y = [logv[i] for i in post]
    post_t = [times[i] for i in post]
    span_post = post_t[-1] - post_t[0]
    # Early level: median of time-binned medians of the pre-onset
    # readings, so recurring operating levels average out instead of
    # skewing a raw median when the pre history is short.
    pre_t = [times[i] for i in pre]
    pre_y = [logv[i] for i in pre]
    if len(pre_t) >= 8:
        pw = max(7.0, (pre_t[-1] - pre_t[0]) / 6.0)
        _, pbv = time_bins(pre_t, pre_y, pw)
        l_early = median(pbv) if pbv else median(pre_y)
    else:
        l_early = median(pre_y) if pre_y else level

    # The first elevated run after onset, and whether it decays.
    thr = l_early + SCAN_DIFF
    run_vals = []
    run_first = None
    run_last = None
    k = 0
    while k < len(post_y) and post_y[k] <= thr:
        k += 1
    dips = 0
    while k < len(post_y):
        if post_y[k] > thr:
            run_vals.append(post_y[k])
            if run_first is None:
                run_first = post_t[k]
            run_last = post_t[k]
            k += 1
        elif dips == 0 and k + 1 < len(post_y) \
                and post_y[k + 1] > thr:
            dips += 1
            k += 1
        else:
            break
    run_count = len(run_vals)
    run_span = (run_last - run_first) if run_count else 0.0
    run_peak = max(run_vals) if run_vals else l_early
    # Transient at the very end: a departure whose readings decay by
    # more than half their elevation within the few days left is a
    # restart transient, not an unconfirmed change (no_change, not
    # insufficient_data).  A step or spike at the end has a flat or
    # rising run, so it is not caught; a spike with a mostly-recovered
    # plateau has a long post span, so the short-span gate excludes it.
    if run_count >= 2 and span_post < 14.0:
        decline = run_vals[0] - run_vals[-1]
        if decline > 0.35 * (run_peak - l_early):
            return LABEL_NONE, None

    # Confirmation: a change needs >=6 active readings strictly
    # before onset spanning >=10 days and >=7 at/after onset
    # spanning >=14 days; anything short of that is unconfirmed.
    if len(pre) < 6 or len(post) < 7:
        return LABEL_INSUF, None
    if pre and times[pre[-1]] - times[pre[0]] < 10.0:
        return LABEL_INSUF, None
    if post and times[post[-1]] - times[post[0]] < 14.0:
        return LABEL_INSUF, None

    # Levels: middle of post, late.  Mid/late levels come from
    # time-binned medians with wide bins, so recurring operating
    # levels average out inside each bin instead of swinging them.
    bwidth = max(7.0, span_post / 8.0)
    bt, bv = time_bins(post_t, post_y, bwidth)
    mid_bv = [v for tt, v in zip(bt, bv)
              if onset + 0.40 * span_post <= tt < onset + 0.70 * span_post]
    late_bv = [v for tt, v in zip(bt, bv)
               if tt >= onset + 0.75 * span_post]
    l_mid = median(mid_bv) if mid_bv else median(post_y)
    l_late = median(late_bv) if late_bv \
        else median(post_y[-max(1, len(post_y) // 4):])
    # Peak from the raw readings: a short spike of only a few readings
    # is diluted away by any rolling median, so it must not be used.
    peak = max(post_y)
    elev = peak - l_early

    # Spike: a genuine multi-reading, multi-day elevation that recovers
    # fully or mostly.
    if elev > SPIKE_DIFF and run_count >= 2 and run_span >= 1.5 \
            and (l_late - l_early) < 0.5 * elev:
        return LABEL_SPIKE, onset

    if l_late - l_early <= delta:
        return LABEL_NONE, None

    # A step or rise must actually leave the old baseline behind: if
    # a large share of the readings from a week after onset on are
    # still down at the old level, this is a recurring operating
    # level, not a change.
    late_post = [y for t, y in zip(post_t, post_y) if t >= onset + 7.0]
    if late_post:
        near = sum(1 for y in late_post if y < l_early + 0.05)
        if near >= 0.30 * len(late_post):
            return LABEL_NONE, None

    # Rise vs step: still climbing late in the post-onset span?  Use
    # a pairwise comparison of the raw readings in the mid window
    # (40-70% of the post span) against those in the late window
    # (>=75%): for a genuine rise almost every late reading exceeds
    # almost every mid reading, while for a step -- or for recurring
    # operating levels -- the two distributions overlap heavily, no
    # matter how their bin medians happen to line up.
    mid_raw = [y for t, y in zip(post_t, post_y)
               if onset + 0.40 * span_post <= t < onset + 0.70 * span_post]
    late_raw = [y for t, y in zip(post_t, post_y)
                if t >= onset + 0.75 * span_post]
    if len(mid_raw) >= 4 and len(late_raw) >= 4:
        # Fraction of late readings above the mid window's median:
        # for a genuine rise almost all late readings clear it, while
        # for a step -- or recurring operating levels -- about half
        # do.  (A median comparison, not all pairs, so a 30,000
        # reading series stays linear time.)
        mid_med = median(mid_raw)
        frac = sum(1 for a in late_raw if a > mid_med) / float(len(late_raw))
        rising = (l_late - l_mid) > 0.10 and frac > 0.80
    else:
        rising = (l_late - l_mid) > 0.15
    if rising:
        return LABEL_RISE, onset
    return LABEL_STEP, onset


def rule_c_tail(times, logv, level, delta):
    """Rule C: clear upward departure only at the very end.

    Returns True when the tail holds 2-5 elevated active readings
    (glitches already removed by the caller) and the tail span -- from
    the midpoint between the last pre-departure active reading and the
    first elevated tail reading to the last active reading -- is under
    7 days.  A decaying restart transient, a return to an earlier high
    regime, or a lone glitch does not trigger it.
    """
    n = len(times)
    if n < 3:
        return False
    # Longest elevated suffix.
    e = n - 1
    while e >= 0 and logv[e] > level + delta:
        e -= 1
    tail = list(range(e + 1, n))
    if not (2 <= len(tail) <= 5):
        return False
    first_tail = tail[0]
    if first_tail == 0:
        return False
    mid = 0.5 * (times[first_tail - 1] + times[first_tail])
    if times[-1] - mid >= 7.0:
        return False
    # Decaying transient? The last tail reading is well below the
    # tail's peak.  (Compared against the peak, not the first half's
    # median: the tail can start with a baseline reading just before
    # the transient, which would otherwise make the first half look
    # low and hide the decay.)
    tail_y = [logv[i] for i in tail]
    tail_peak = max(tail_y)
    if tail_y[-1] < tail_peak - 0.3 * (tail_peak - level):
        return False
    # Return to an earlier high regime? Compare with the highest earlier
    # rolling level (excluding the tail itself).
    pre_y = logv[:first_tail]
    if len(pre_y) >= 5:
        pre_smooth = rolling_median(pre_y, 5)
        if max(pre_smooth) > median(tail_y) - delta * 0.5:
            return False
    return True


def classify(timestamps, values):
    """Classify one series; returns {"label": ..., "onset_time": ...}."""
    n = len(timestamps)
    if n < 4:
        return {"label": LABEL_INSUF, "onset_time": None}
    ts = list(timestamps)
    vs = list(values)
    act = active_mask(vs, ts)
    a_t = [t for t, a in zip(ts, act) if a]
    a_v = [v for v, a in zip(vs, act) if a]
    # Rule A: fewer than 15 active readings (glitches count as active).
    if len(a_t) < 15:
        return {"label": LABEL_INSUF, "onset_time": None}
    # Rule B: active span under 14 days (glitch timestamps count).
    if a_t[-1] - a_t[0] < 14.0:
        return {"label": LABEL_INSUF, "onset_time": None}

    a_y = [math.log(v) for v in a_v]
    g = glitch_mask(a_t, a_y)
    t = [x for x, bad in zip(a_t, g) if not bad]
    y = [v for v, bad in zip(a_y, g) if not bad]
    if len(t) < 15:
        # After glitch removal too few clean readings remain to judge.
        return {"label": LABEL_INSUF, "onset_time": None}
    smooth = rolling_median(y, 5)
    span = t[-1] - t[0]
    width = max(span / 36.0, 1.0)

    dep, l_pre = scan_departure(t, y)
    if dep is not None:
        onset = onset_from_index(t, sustained_start(t, y, dep, l_pre))
        label, ot = classify_change(t, y, smooth, onset, None,
                                    SCAN_DIFF, width)
        if label != LABEL_NONE:
            if label in (LABEL_STEP, LABEL_RISE):
                # Place the onset at the final sustained departure,
                # not at an earlier upper-operating-level block.
                ot = final_onset(t, y, dep, l_pre)
            return {"label": label, "onset_time": ot}
        # A departure that classifies as no change (late level back at
        # baseline without a spike shape) is still a shape judgement:
        # fall through to the tail check, then no_change.

    # Rule C: late-only short departure.  Baseline = median of the
    # first quarter of clean readings.
    level = median(y[:max(3, len(y) // 4)])
    if rule_c_tail(t, y, level, SCAN_DIFF):
        return {"label": LABEL_INSUF, "onset_time": None}
    return {"label": LABEL_NONE, "onset_time": None}


def process_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as fh:
        data = json.loads(fh.read())
    result = classify(data["timestamps"], data["values"])
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(result, separators=(",", ":")) + "\n")


def main(argv):
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    for fn in names:
        stem = fn[:-3]
        process_file(os.path.join(in_dir, fn),
                     os.path.join(out_dir, stem + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
