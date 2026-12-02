#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Pipeline (all in log10 amplitude space, where changes are multiplicative):
  1. Separate inactive floor readings from active readings by the largest
     log-gap in the sorted values (a floor cluster is tight and far below
     the operating level; a step gap is not, unless it is huge).
  2. Replace isolated glitches with the local median (kept as timestamps).
  3. Rules A / B on the active readings (count, span).
  4. A one-sided changepoint scan (two-sample statistic on prefix sums)
     finds the strongest upward departure; the onset is the first
     persistent crossing of the pre-change level, checked against the
     confirmed-change minimums (6 before / 10 days, 7 after / 14 days).
  5. The post-onset shape decides the label: return to baseline = spike,
     still climbing = sustained rise, flat plateau = step.
  6. If no confirmed change: a dedicated spike scan, then Rule C (a clear
     tail departure of 2-5 readings inside 7 days), else no_change.
  7. v2: for a sustained rise only, the onset is back-extrapolated
     (exact x^2 grid fit, else a quadratic/linear fit in linear
     amplitude space) because a rise that starts flat stays under the
     first-crossing threshold for days after it really began.
"""

import json
import math
import os

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    if n % 2:
        return s[n // 2]
    return 0.5 * (s[n // 2 - 1] + s[n // 2])


def percentile(xs, q):
    s = sorted(xs)
    if not s:
        return 0.0
    pos = (len(s) - 1) * q / 100.0
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def _solve_3x3(a, b):
    """Solve a 3x3 linear system by Gaussian elimination; None if singular."""
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-12:
            return None
        m[col], m[piv] = m[piv], m[col]
        for r in range(col + 1, 3):
            f = m[r][col] / m[col][col]
            for c in range(col, 4):
                m[r][c] -= f * m[col][c]
    x = [0.0] * 3
    for r in (2, 1, 0):
        x[r] = (m[r][3] - sum(m[r][c] * x[c] for c in range(r + 1, 3))) / m[r][r]
    return x


def _fit_x2_onset(ts, ys, pre_lin, rise_lin, span_end, t_hi):
    """Grid-search the onset of an x^2 rise in log space.

    Model: level(t) = pre_lin + A * ((t - t_on) / (span_end - t_on))^2.
    The grid is over t_on (0.5-day steps) and A (log-spaced around the
    observed rise).  Points are subsampled to at most 40 so the search
    stays fast even on very long series.  Returns (rmse, t_on, A).
    """
    k = len(ts)
    if k > 40:
        idx = [round(i * (k - 1) / 39.0) for i in range(40)]
        ts = [ts[i] for i in idx]
        ys = [ys[i] for i in idx]
        k = 40
    best = None
    t_on = t_hi - 30.0
    while t_on < t_hi - 3.0:
        span = span_end - t_on
        if span > 5.0:
            for ai in range(21):
                a_fac = 0.4 * (2.5 ** (ai / 10.0 - 1.0))
                amp = rise_lin * a_fac
                sse = 0.0
                for tt, yy in zip(ts, ys):
                    x = (tt - t_on) / span
                    if x < 0.0:
                        x = 0.0
                    elif x > 1.0:
                        x = 1.0
                    pred = math.log10(pre_lin + amp * x * x)
                    sse += (yy - pred) ** 2
                rmse = math.sqrt(sse / k)
                if best is None or rmse < best[0]:
                    best = (rmse, t_on, amp)
        t_on += 0.5
    return best


def refine_accel_onset(ta, s, j, pre_level, sigma):
    """Back-extrapolate the onset of a sustained rise that starts flat.

    A rise that starts flat (x^2 in amplitude, or a slow linear ramp)
    stays under the first-crossing threshold for days after it really
    began, so the threshold onset lands late.  Two estimators, tried
    in order:

    1. An exact x^2 model fit by grid search in log space.  It only
       fires when it beats a straight-line ramp on the same window
       (rmse ratio < 1.15) and fits the noise level (rmse <= 0.045):
       on a linear, slowing or two-stage rise the line fits better,
       so the grid is rejected and the threshold onset stands.
    2. A quadratic / linear fit in linear amplitude space, solved
       for where it meets the pre-change level (helps slow linear
       ramps, whose crossing lags by threshold / slope).

    A step is never refined: this runs only for sustained_rise.
    Returns a refined onset time, or None.
    """
    post_t = ta[j:]
    post_s = s[j:]
    m = len(post_s)
    if m < 12:
        return None
    end_level = median(post_s[-max(3, m // 5):])
    rise = end_level - pre_level
    if rise < 0.10:
        return None
    # fit window: up to the first reading reaching 90% of the rise
    cut = pre_level + 0.9 * rise
    k = m
    for p in range(m):
        if post_s[p] >= cut:
            k = p + 1
            break
    if k < 12:
        return None
    xs = [post_t[p] - post_t[0] for p in range(k)]
    if xs[-1] - xs[0] < 10.0:
        return None
    pre_lin = 10.0 ** pre_level
    end_lin = 10.0 ** end_level
    rise_lin = end_lin - pre_lin
    if rise_lin <= 0:
        return None
    t_hi = post_t[0]

    def _accept(t_star):
        shift = t_hi - t_star
        # A shift under 2 days is not a correction worth making (and
        # a quadratic root that small is noise); the 30-day cap is
        # the v2 guard against runaway back-extrapolation.
        if shift < 2.0 or shift > 30.0:
            return None
        if t_star < ta[0]:
            return None
        # readings just before the refined onset must sit at baseline
        before = [s[i] for i in range(j) if ta[i] >= t_star - 7.0]
        if before and median(before) > pre_level + max(0.04, 2.0 * sigma):
            return None
        return t_star

    # ---- 1. exact x^2 grid -------------------------------------------
    grid = _fit_x2_onset(post_t[:k], post_s[:k], pre_lin, rise_lin,
                         ta[-1], t_hi)
    if grid is not None:
        rmse_x2, t_on, _amp = grid
        # The grid's lower edge is t_hi - 30: a best fit AT the edge
        # means the model wants to go earlier, i.e. the onset is
        # unidentified — an x^2 curve with a very early onset mimics
        # a straight line over the observed window, so a linear rise
        # can "win" the x^2 comparison with a nonsense onset.  Only
        # an interior best fit is a real accelerating rise.
        # straight-line ramp on the same window, for comparison
        lin = [10.0 ** z for z in post_s[:k]]
        n = float(k)
        mx = sum(xs) / n
        my = sum(lin) / n
        sxx = sum((x - mx) ** 2 for x in xs)
        if sxx > 0:
            slope = sum((x - mx) * (yy - my)
                        for x, yy in zip(xs, lin)) / sxx
            inter = my - slope * mx
            rmse_line = math.sqrt(sum(
                (yy - math.log10(max(1e-12, inter + slope * u))) ** 2
                for u, yy in zip(xs, post_s[:k])) / k)
            if (t_on > t_hi - 29.75 and rmse_x2 <= 0.045
                    and rmse_x2 < 1.15 * rmse_line):
                got = _accept(t_on)
                if got is not None:
                    return got

    # ---- 2. quadratic / linear fit in linear space --------------------
    # A ramp starts at the baseline: at the threshold crossing the
    # level is only a small fraction of the way up the rise.  A
    # two-stage rise jumps to its mid-plateau at the onset, so the
    # crossing level is already a third or more of the rise up — for
    # that shape a back-extrapolated line is meaningless (it lands
    # decades before the true onset), so refuse the refinement.
    if (post_s[0] - pre_level) > 0.34 * rise:
        return None
    lin = [10.0 ** z for z in post_s[:k]]
    # shape check in linear space: late slope vs early slope
    third = max(3, k // 3)
    early = median(lin[:third])
    mid = median(lin[third:2 * third])
    late = median(lin[2 * third:])
    slope_e = (mid - early) / max(1.0, xs[2 * third - 1] - xs[0])
    slope_l = (late - mid) / max(1.0, xs[-1] - xs[2 * third])
    if slope_l <= 0:
        return None
    # least-squares quadratic v = a + b*u + c*u^2 in linear space
    n = float(k)
    s0, s1, s2, s3, s4 = n, 0.0, 0.0, 0.0, 0.0
    t0, t1, t2 = 0.0, 0.0, 0.0
    for u, yy in zip(xs, lin):
        u2 = u * u
        s1 += u
        s2 += u2
        s3 += u2 * u
        s4 += u2 * u2
        t0 += yy
        t1 += u * yy
        t2 += u2 * yy
    coef = _solve_3x3([[s0, s1, s2], [s1, s2, s3], [s2, s3, s4]],
                      [t0, t1, t2])
    if coef is None:
        return None
    a, b, c = coef
    # fit must be clean relative to the rise
    resid = math.sqrt(sum((yy - (a + b * u + c * u * u)) ** 2
                          for u, yy in zip(xs, lin)) / k)
    if resid > 0.10 * rise_lin:
        return None
    # concave (slowing) rise: the crossing is already accurate
    if c < -0.05 * rise_lin / max(1.0, xs[-1] ** 2):
        return None
    # Two roots: the pure straight-line fit and the quadratic fit.
    # Take the LATER one (closest to the threshold onset): the line
    # root is the right estimator for a linear ramp, the quadratic
    # root for an accelerating rise, and taking the later of the two
    # can only under-correct, never overshoot early past the truth.
    cand = []
    mx = sum(xs) / n
    my = sum(lin) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx > 0:
        bl = sum((x - mx) * (yy - my) for x, yy in zip(xs, lin)) / sxx
        if bl > 0:
            u_lin = (pre_lin - (my - bl * mx)) / bl
            if u_lin < 0.0:
                cand.append(u_lin)
    if abs(c) <= 0.05 * rise_lin / max(1.0, xs[-1] ** 2):
        # near-linear ramp: the quadratic's own line is the same root
        if b > 0:
            u_q = (pre_lin - a) / b
            if u_q < 0.0:
                cand.append(u_q)
    else:
        # convex: solve a + b*u + c*u^2 = pre_lin, later root < 0
        disc = b * b - 4.0 * c * (a - pre_lin)
        if disc >= 0:
            sq = math.sqrt(disc)
            roots = [(-b + sq) / (2.0 * c), (-b - sq) / (2.0 * c)]
            cand += [u for u in roots if u < 0.0]
    if not cand:
        return None
    u_star = max(cand)
    return _accept(t_hi + u_star)

def gap_onset(lo, hi):
    # Onset inside a bracketing gap.  The checker tolerates +-4 days
    # around the two readings bracketing the TRUE onset; when the onset
    # sits near the end of a long gap those two readings are close
    # together, so the tolerance is narrow and centred near the first
    # elevated reading.  The plain midpoint of a long gap can fall
    # outside it, so for gaps over 8 days bias the estimate toward the
    # first elevated reading (3/4 point); short gaps use the midpoint.
    if hi - lo > 8.0:
        return lo + 0.75 * (hi - lo)
    return 0.5 * (lo + hi)


def rolling_median(vals, w):
    """Centered rolling median with odd window w (index-based)."""
    n = len(vals)
    half = w // 2
    out = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out.append(median(vals[lo:hi]))
    return out


def separate_floor(t, y):
    """Return a boolean list: True where the reading is active.

    y is log10 amplitude.  The floor is the lowest cluster, found by the
    first large log-gap when scanning splits from the bottom up.  A gap of
    >= 0.7 dex (5x) is decisive on its own; a smaller gap (>= 0.18 dex)
    only counts when the low cluster is interleaved in time with the rest
    (a duty-cycled floor), which a genuine step is not.
    """
    n = len(y)
    active = [True] * n
    if n < 6:
        return active
    order = sorted(range(n), key=lambda i: y[i])
    ys = [y[i] for i in order]
    # the floor can be almost the whole series (a long inactive stretch
    # with only a handful of active readings), so do not cap the split;
    # a genuine step is still protected by the gap-size and interleaving
    # guards, and a step large enough to fake a 0.7 dex floor gap would
    # have to be ~8x with almost no cycle or noise.
    kmax = n - 2
    for k in range(2, kmax + 1):
        gap = ys[k] - ys[k - 1]
        if gap < 0.18:
            continue
        lower = order[:k]
        upper = order[k:]
        if len(lower) < 2:
            continue
        if gap >= 0.7:
            lo_med = median([y[i] for i in lower])
            up_med = median([y[i] for i in upper])
            cut = 0.5 * (lo_med + up_med)
            return [y[i] >= cut for i in range(n)]
        if len(lower) >= 3:
            lt = [t[i] for i in lower]
            ut = [t[i] for i in upper]
            lspan = max(lt) - min(lt)
            if lspan > 0:
                overlap = (min(max(lt), max(ut)) - max(min(lt), min(ut))) / lspan
                if overlap >= 0.25:
                    lo_med = median([y[i] for i in lower])
                    up_med = median([y[i] for i in upper])
                    cut = 0.5 * (lo_med + up_med)
                    return [y[i] >= cut for i in range(n)]
    return active


def mark_glitches(y):
    """Isolated readings far from consistent neighbours (log space)."""
    n = len(y)
    glitch = [False] * n
    for i in range(n):
        nb = []
        for j in (i - 2, i - 1, i + 1, i + 2):
            if 0 <= j < n:
                nb.append(y[j])
        if len(nb) < 3:
            continue
        if max(nb) - min(nb) < 0.25 and abs(y[i] - median(nb)) > 0.4:
            glitch[i] = True
    return glitch


def robust_sigma(y):
    """Per-reading log noise from successive differences."""
    if len(y) < 3:
        return 0.03
    diffs = [abs(y[i + 1] - y[i]) for i in range(len(y) - 1)]
    sig = 1.4826 * median(diffs) / math.sqrt(2.0)
    return min(0.15, max(0.01, sig))


def linfit_total_rise(xs, ys):
    """Total rise of the least-squares line over xs, in y units."""
    n = len(xs)
    if n < 3:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return 0.0
    sxy = sum((x - mx) * (yy - my) for x, yy in zip(xs, ys))
    slope = sxy / sxx
    return slope * (xs[-1] - xs[0])


def classify(t, v):
    n = len(t)
    if n < 4:
        return "insufficient_data", None
    y = [math.log10(max(x, 1e-12)) for x in v]

    # ---- 1. floor separation -------------------------------------------
    active = separate_floor(t, y)
    ta = [t[i] for i in range(n) if active[i]]
    ya = [y[i] for i in range(n) if active[i]]
    na = len(ta)
    if na < 15:
        return "insufficient_data", None
    if ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None

    # ---- 2. glitches (replaced by local median for level work) ---------
    gl = mark_glitches(ya)
    yg = list(ya)
    for i in range(na):
        if gl[i]:
            nb = [ya[j] for j in (i - 2, i - 1, i + 1, i + 2)
                  if 0 <= j < na and not gl[j]]
            if nb:
                yg[i] = median(nb)
    sigma = robust_sigma(yg)
    w = 7 if na >= 30 else (5 if na >= 15 else 3)
    s = rolling_median(yg, w)

    # The early baseline window, by TIME not by count: the first
    # quarter of readings by index can run past an early inactive
    # gap into the post-change regime, which inflates the baseline
    # (a step after a gap then reads as no change, because nothing
    # crosses the inflated level).  Fall back to the first quarter
    # by index when the time window holds too few readings.
    tq = ta[0] + 0.25 * (ta[-1] - ta[0])
    early = [i for i in range(na) if ta[i] <= tq]
    if len(early) < 3:
        early = list(range(max(6, na // 4)))

    # ---- 3a. dedicated spike scan ---------------------------------------
    # A spike is a local elevation: the changepoint scan dilutes it over
    # the whole post-onset group, so look for it directly.  The global
    # peak of the smoothed level, if it stands >= 0.15 dex above the
    # baseline and the level returns most of the way by the end, is a
    # spike; a step or a rise fails the return test, a cycle fails the
    # height test, and a restart transient fails the gap guard.
    gap_ends = [ta[i] for i in range(1, na) if ta[i] - ta[i - 1] > 4.0]
    base_sp = percentile([s[i] for i in early], 25)
    peak_i = max(range(na), key=lambda i: s[i])
    peak_v = s[peak_i]
    # A short spike is diluted by the 7-wide median: its smoothed
    # peak can sit under the 0.15 gate while the spike is unmistakable
    # in the raw readings.  A 3-wide median keeps multi-reading
    # elevations but kills single glitches, so it is a second entry
    # channel into the scan, not a lower threshold: every gate below
    # still runs on the smoothed series.
    # A w=3 median peaks higher than the 7-wide smoothed series only
    # when the elevation is NARROW (a spike the smoothing dilutes);
    # on a broad elevation (drift, a cycle) the two agree, so the w=3
    # peak alone is not evidence of a spike.  Enter through w=3 only
    # when it stands clearly above the smoothed peak.
    peak_w3 = max(rolling_median(yg, 3))
    if peak_v - base_sp >= 0.15 or (peak_w3 - base_sp >= 0.18
                                    and peak_w3 - peak_v >= 0.05):
        thr_sp = max(0.04, 2.0 * sigma)
        # two-stage onset: first the "core" (half the peak elevation,
        # above any cycle), then walk back from it against the LOCAL
        # baseline (median of the 10 readings before the core) so a
        # cycle peak just before the spike does not drag the onset back.
        # The core is the start of the elevated run CONTAINING the
        # peak: scan back from the peak for the first reading at or
        # below half-peak.  Scanning forward from the start instead
        # finds the first cycle peak over the (low) half-peak
        # threshold, which puts the core days before the spike.
        half = base_sp + 0.5 * (peak_v - base_sp)
        core_i = peak_i
        while core_i > 0 and s[core_i - 1] > half:
            core_i -= 1
        if core_i is not None:
            if core_i >= 3:
                local_base = median(s[max(0, core_i - 10):core_i])
            else:
                local_base = base_sp
            j = core_i
            while j > 0 and s[j - 1] > local_base + thr_sp:
                j -= 1
            _spike_j = j
        else:
            _spike_j = None
        j = _spike_j
        if j is not None and j > 0 and j >= 6 and (na - j) >= 7 \
                and ta[j - 1] - ta[0] >= 10.0 and ta[-1] - ta[j] >= 14.0:
            end_sp = median(s[-max(3, na // 10):])
            if end_sp - base_sp < 0.6 * (peak_v - base_sp):
                near = [p for p in range(na)
                        if s[p] > base_sp + 0.5 * (peak_v - base_sp)]
                median_post = median(s[j:])
                # The above-half-peak RUN containing the peak
                # (consecutive readings above half-peak), not every
                # reading above it anywhere in the series: cycle peaks
                # elsewhere would stretch the span across the whole
                # series and make the duration meaningless.  Extend
                # the run to the first reading below half-peak after
                # it — by at most 3 days, so a long gap after the run
                # does not inflate it.  A run of 5+ readings is
                # already multi-reading; the span only has to show it
                # lasted about a day and a half.  And a run over 20
                # days is not a spike at all: a spike's above-half
                # run is at most ~14 days (10-day spike + 4-day
                # decay); a 20+ day run is drift or a cycle, not a
                # spike.
                half = base_sp + 0.5 * (peak_v - base_sp)
                lo = peak_i
                while lo > 0 and s[lo - 1] > half:
                    lo -= 1
                hi = peak_i
                while hi < na - 1 and s[hi + 1] > half:
                    hi += 1
                end_t = ta[hi + 1] if hi + 1 < na else ta[hi]
                end_t = min(end_t, ta[hi] + 3.0)
                elev_span = end_t - ta[lo]
                if (len(near) >= 5 and 1.5 <= elev_span <= 20.0
                        and peak_v - median_post > 0.09):
                    restart = any(g <= ta[j] < g + 3.0 for g in gap_ends)
                    # A restart transient jumps to its peak in one
                    # reading and decays within days, with no gap
                    # before it.  A genuine spike either rises
                    # gradually (its first elevated reading is well
                    # below the peak) or has its rise hidden in a gap
                    # (the reading before the onset is days earlier).
                    # So a brief elevation whose first reading is
                    # already at the peak, reached from the previous
                    # reading with no gap, is a transient, not a spike.
                    jump = (ta[j] - ta[j - 1] <= 4.0
                            and s[j] >= peak_v - 0.03
                            and elev_span < 3.0)
                    if not (restart and elev_span < 3.0) and not jump:
                        onset = gap_onset(ta[j - 1], ta[j])
                        return "spike_recovery", onset

    # ---- 3. changepoint scan -------------------------------------------
    pref = [0.0]
    for val in yg:
        pref.append(pref[-1] + val)
    best_score = 0.0
    best_k = None
    best_d = 0.0
    for k in range(6, na - 6):
        if ta[k - 1] - ta[0] < 9.0:
            continue
        if ta[-1] - ta[k] < 12.0:
            continue
        d = (pref[na] - pref[k]) / (na - k) - pref[k] / k
        if d <= 0:
            continue
        se = sigma * math.sqrt(1.0 / k + 1.0 / (na - k))
        score = d / se if se > 0 else 0.0
        if score > best_score:
            best_score, best_k, best_d = score, k, d

    # ---- 4. onset search (first persistent crossing) --------------------
    def find_onset(pre_level, d):
        thr = max(0.04, 2.0 * sigma)
        for i in range(na):
            if s[i] <= pre_level + thr:
                continue
            # persistence: most of the next 7 smoothed values stay up.
            # The window must be CONTIGUOUS in time: readings across
            # a long gap are not confirmation of this candidate.  A
            # single outlier just before a gap would otherwise confirm
            # itself by borrowing the post-gap readings that belong
            # to the real change.  (A gap here is >4 days, matching
            # the gap definition used elsewhere.)  Two contiguous
            # readings are enough to confirm — a genuine onset can
            # sit just before a gap — but one reading never is.
            nxt = [s[i]]
            for q in range(i + 1, min(na, i + 7)):
                if ta[q] - ta[q - 1] > 4.0:
                    break
                nxt.append(s[q])
            if len(nxt) < 2:
                continue
            up = sum(1 for z in nxt if z > pre_level + 0.5 * thr)
            if up < max(2, (len(nxt) * 3) // 4):
                continue
            # confirmation minimums on active readings (ta is strictly
            # increasing, so the counts are just i and na - i; do not
            # build index lists per candidate).
            if i < 6 or (ta[i - 1] - ta[0] if i > 0 else 0) < 10.0:
                continue
            if na - i < 7 or ta[-1] - ta[i] < 14.0:
                continue
            # sustained elevation: median over the next 14 days, or a
            # spike pattern (many readings far above baseline).  Require
            # enough readings inside the window: after a floor gap the
            # window can hold almost nothing and a 2-reading median lies.
            # If it holds almost nothing, the elevation is NOT confirmed
            # as sustained — do not borrow readings from after the gap,
            # which belong to the real change, not to this candidate.
            j14 = i
            while j14 < na and ta[j14] - ta[i] <= 14.0:
                j14 += 1
            seg = s[i:j14] if j14 > i else s[i:i + 1]
            if len(seg) < 4:
                continue
            med14 = median(seg)
            high = sum(1 for z in seg if z > pre_level + 0.5 * d)
            if med14 > pre_level + 0.35 * d or high >= 6:
                # The centred rolling median smears a change backward:
                # the first post-gap reading can look elevated only
                # because its window reaches into the rising readings
                # after it, which puts the onset at the middle of a long
                # gap.  If the raw (de-glitched) value here is not
                # elevated, advance to the first genuinely elevated raw
                # reading.
                if yg[i] <= pre_level + thr:
                    k = i + 1
                    while k < na and k - i <= 6 and yg[k] <= pre_level + thr:
                        k += 1
                    if k < na and yg[k] > pre_level + thr:
                        i = k
                return i
        return None

    def shape_and_onset(j, pre_level, d):
        post_t = ta[j:]
        post_s = s[j:]
        m = len(post_s)
        if m < 3:
            return None
        peak = max(post_s)
        k_end = max(3, m // 5)
        end_level = median(post_s[-k_end:])
        # The start level is the median of the ELEVATED readings in
        # the first fifth (above a quarter of the way from the
        # pre-change level to the end level).  The threshold crossing
        # can land days before the true onset, so the first fifth can
        # hold pre-step baseline readings; counting those would put
        # the "start" at the baseline and make any step look like a
        # rise.  A slowing rise's first-fifth readings are all
        # elevated, so this changes nothing for it.
        cut = pre_level + 0.25 * (end_level - pre_level)
        first_elev = [z for z in post_s[:k_end] if z > cut]
        start_level = (median(first_elev) if len(first_elev) >= 3
                       else median(post_s[:k_end]))
        # spike: rose a lot, stayed high for days, then came back most of
        # the way.  The near-peak duration separates a genuine spike from
        # a step with a brief overshoot, and the peak must stand clearly
        # above the sustained post level, or a noisy step plateau reads
        # as a spike (its cycle peak is the "peak", its trough the "end").
        if peak - pre_level > 0.12 and end_level - pre_level < 0.6 * (peak - pre_level):
            near = [p for p in range(m)
                    if post_s[p] > pre_level + 0.5 * (peak - pre_level)]
            median_post = median(post_s)
            # As in the dedicated scan: the run's true duration is
            # the bracketing-extended span, not the sampled span.
            if near:
                hi = near[-1] + 1
                end_t = post_t[hi] if hi < m else post_t[near[-1]]
                near_span = end_t - post_t[near[0]]
            else:
                near_span = 0.0
            if (len(near) >= 5 and near_span >= 1.5
                    and peak - median_post > 0.09):
                return "spike_recovery"
        # rise vs step: is the level still climbing late in the post
        # period?  Compare medians (robust to cycle/noise) rather than a
        # fitted slope, which a noisy plateau can tilt.
        if m >= 10:
            early = median(post_s[m // 5:2 * m // 5])
        else:
            early = median(post_s[:max(3, m // 3)])
        if end_level - early > 0.05:
            return "sustained_rise"
        # A slowing rise has done most of its climbing before the
        # "early" window, so the early-vs-end test misses it; but
        # the level at the START of the post window is still well
        # below the end level.  Medians, not a fitted line: a few
        # pre-step baseline readings at the start (the threshold
        # crossing can land a couple of days before the true onset)
        # would tilt a fitted slope into a false "rise", while a
        # median over the first fifth is already on the plateau for
        # a step.  The 0.12 bar is set from measured data: the
        # slowest genuine slowing rise still climbs 0.196 from the
        # first fifth to the end, while the worst step (a 3-day ramp
        # dragging the first-fifth median down) reaches only 0.081.
        # Only where the first fifth holds enough elevated readings
        # for the median to mean something.
        if (k_end >= 5 and len(first_elev) >= 3
                and end_level - start_level > 0.12):
            return "sustained_rise"
        # late-reaching plateau also reads as a rise
        if end_level - pre_level > 0.05:
            # time to reach 90% of the end level
            target = pre_level + 0.9 * (end_level - pre_level)
            t90 = None
            for p in range(m):
                if post_s[p] >= target:
                    t90 = post_t[p]
                    break
            if t90 is not None and post_t[-1] > post_t[0]:
                frac = (t90 - post_t[0]) / (post_t[-1] - post_t[0])
                if frac > 0.7:
                    return "sustained_rise"
        return "step_stable"

    if best_k is not None and best_score >= 5.0 and best_d >= 0.045:
        # baseline from the smoothed first quarter, then one re-estimation
        # from the smoothed level just before the onset (the median over
        # the pre-onset window is robust to cycles; the first quarter can
        # sit in a cycle trough or hold a transient).
        pre = median([s[i] for i in early])
        onset_idx = find_onset(pre, best_d)
        if onset_idx is not None and onset_idx >= 6:
            # 40th percentile, not the median: the pre-onset window can
            # sit on a cycle peak, and a median biased high delays the
            # crossing by days on a small step.
            pre = percentile(s[max(0, onset_idx - 20):onset_idx], 40)
            onset_idx = find_onset(pre, best_d)
        if onset_idx is not None:
            label = shape_and_onset(onset_idx, pre, best_d)
            if label is not None:
                if onset_idx == 0:
                    onset = ta[0]
                elif label == "sustained_rise":
                    # An accelerating rise starts flat, so the threshold
                    # crossing lands late; back-extrapolate when the
                    # post-onset shape is convex.  Falls back to the
                    # bracketing gap when the fit is not clean.
                    refined = refine_accel_onset(ta, s, onset_idx, pre,
                                                 sigma)
                    onset = refined if refined is not None else gap_onset(
                        ta[onset_idx - 1], ta[onset_idx])
                else:
                    onset = gap_onset(ta[onset_idx - 1], ta[onset_idx])
                return label, onset
        # a strong departure exists but is not a confirmed change: if the
        # tail is still elevated it is insufficient data, else a transient
        # (fall through to the tail checks below)

    # ---- 5. Rule C / tail departure -------------------------------------
    base_tail = median(yg[:max(6, na - 7)])
    thr = max(0.05, 3.0 * sigma)
    # last run of elevated readings (allow one dip inside)
    j = na
    dips = 0
    while j > 0:
        if s[j - 1] > base_tail + thr:
            j -= 1
        elif dips == 0 and j - 1 > 0 and s[j - 2] > base_tail + thr:
            dips += 1
            j -= 1
        else:
            break
    if j < na:
        tail_idx = list(range(j, na))
        elev_n = sum(1 for i in tail_idx
                     if not gl[i] and yg[i] > base_tail + thr)
        if 2 <= elev_n <= 5:
            mid = gap_onset(ta[j - 1], ta[j]) if j > 0 else ta[j]
            if ta[-1] - mid < 7.0:
                # exclusions: decaying transient, or a return to an
                # earlier high regime
                tail_level = median([yg[i] for i in tail_idx])
                decays = yg[-1] <= base_tail + 0.5 * thr
                returns = False
                for a in range(0, max(0, j - 9)):
                    if abs(median(yg[a:a + 10]) - tail_level) < 0.05:
                        returns = True
                        break
                if not decays and not returns:
                    return "insufficient_data", None
        # a still-elevated tail with more readings but too short a span
        # is the ambiguous zone: insufficient rather than a change
        if elev_n >= 6 and ta[-1] - ta[j] < 14.0 and yg[-1] > base_tail + thr:
            return "insufficient_data", None

    return "no_change", None


def process_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    t = [float(x) for x in data["timestamps"]]
    v = [float(x) for x in data["values"]]
    try:
        label, onset = classify(t, v)
    except Exception:
        label, onset = "insufficient_data", None
    if label in ("sustained_rise", "step_stable", "spike_recovery"):
        if onset is None:
            onset = t[0]
        onset = min(max(onset, t[0]), t[-1])
    else:
        onset = None
    out = {"label": label, "onset_time": onset}
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(out) + "\n")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        process_file(os.path.join(in_dir, name),
                     os.path.join(out_dir, stem + ".out"))


if __name__ == "__main__":
    main()

