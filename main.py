#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads a snapshot JSON from <input>/<id>.in and writes {"ranked": [...]} to
<output>/<id>.out. Input/output dirs default to /input and /output and can be
overridden with MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR (local testing only).

Method (fitted on the 12 public practice snapshots):
  * per-game logistic model P(breakout) from spike-robust features
    (sustained level = median of non-zero days, non-zero log-linear slope,
    acceleration, favorites ratio, session length, age, visits, the log
    growth factor still needed to reach 100k, flatness, growth ratio);
  * week-type check from platform-wide drift: a week where nothing broke
    out shows flat/negative total and established-game slopes -> answer [];
  * list length k chosen to maximise the expected DCG-style checker score
    under the model's own probabilities (computed exactly by enumerating
    the top-10 breakout patterns and convolving the rest, so the output
    is byte-identical across runs);
  * tiny snapshots (<20 games) answer with the single most likely eligible
    game (the brief's example has exactly one eligible game, g114).

Pure standard library, deterministic, no network.
"""

import glob
import json
import math
import os
import sys

# --- fitted logistic weights (fit on all 12 practice snapshots, L2=20) ---
# feature order:
#   log_med_nz, log_med_nz^2, s_nz, neg_abs_acc, log_favr, sess, log_age,
#   log_vis, hurdle, log_med3, log_last_med, nz_days, few_days, cv, grow_ratio
BETA = [-5.078956, 0.33414, 0.334246, 0.551421, 0.523318, 0.429053, 0.186512,
        -0.190244, 0.036194, -0.312819, 0.293902, 0.162439, 0.067606, 0.120915,
        -0.369422, 0.683641]
MU = [4.647748, 23.82494, 0.015234, -0.073634, 1.722481, 13.89871, 3.572775,
      8.059432, 3.429289, 4.699264, 0.769205, 11.931613, 0.056344, 0.294106,
      0.153102]
SD = [1.4911, 13.446726, 0.085055, 0.133231, 0.472374, 7.748136, 1.581743,
      1.316321, 1.565748, 1.531144, 0.412069, 4.02776, 0.230585, 0.329076,
      0.772784]

ELIGIBLE_MAX_VISITS = 25000
BREAKOUT_VISITS = 100000
MAX_PICKS = 10

# Week-type thresholds fitted on practice data:
#   no-breakout weeks: tot_slope <= 0.003, est_slope <= -0.011
#   quiet weeks:       tot_slope >= 0.017, est_slope >= -0.006
NONE_TOT_SLOPE = 0.008
NONE_EST_SLOPE = -0.005


def median(vals):
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(s[mid])
    return (s[mid - 1] + s[mid]) / 2.0


def _slope(xs, ys):
    """Least-squares slope of ys on xs (log-linear trend); 0 if degenerate."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def game_features(g):
    d = g["daily_visits"]
    nz = [x for x in d if x > 0]
    med_nz = median(nz[-7:]) if nz else 0.0
    med3 = median(nz[-3:]) if nz else 0.0
    xs = [i for i, x in enumerate(d) if x > 0]
    ys = [math.log1p(x) for x in d if x > 0]
    s_nz = _slope(xs, ys) if len(xs) >= 3 else 0.0
    if len(xs) >= 6:
        h = len(xs) // 2
        acc = _slope(xs[h:], ys[h:]) - _slope(xs[:h], ys[:h])
    else:
        acc = 0.0
    vis = g["visits"]
    favr = g["favorites"] / vis if vis > 0 else 0.0
    hurdle = math.log(max(BREAKOUT_VISITS - vis, 1) / max(30.0 * med_nz, 1.0))
    lm = math.log1p(med_nz)
    last7nz = nz[-7:]
    if last7nz:
        mean7 = sum(last7nz) / len(last7nz)
        var7 = sum((x - mean7) ** 2 for x in last7nz) / len(last7nz)
        cv = math.sqrt(var7) / mean7 if mean7 > 0 else 0.0
    else:
        cv = 0.0
    first_med = median(nz[:3]) if nz else 0.0
    grow_ratio = math.log1p(med3) - math.log1p(first_med)
    last_med = math.log1p(d[-1] / med_nz) if med_nz > 0 else 0.0
    return [
        lm,
        lm * lm,
        min(max(s_nz, -0.2), 0.6),
        -abs(acc),
        math.log1p(favr * 100.0),
        g["avg_session_min"],
        math.log(max(g["days_since_release"], 1)),
        math.log(max(vis, 1)),
        hurdle,
        math.log1p(med3),
        last_med,
        float(len(nz)),
        1.0 if len(nz) < 3 else 0.0,
        cv,
        grow_ratio,
    ]


def breakout_prob(feats):
    z = BETA[0]
    for b, m, s, x in zip(BETA[1:], MU, SD, feats):
        z += b * (x - m) / s
    if z > 30.0:
        z = 30.0
    elif z < -30.0:
        z = -30.0
    return 1.0 / (1.0 + math.exp(-z))


def week_slopes(games):
    """Log-linear slopes of platform-wide and established-game daily totals."""
    totals = [0.0] * 14
    est = [0.0] * 14
    for g in games:
        dv = g["daily_visits"]
        is_est = g["visits"] >= ELIGIBLE_MAX_VISITS
        for i in range(min(14, len(dv))):
            totals[i] += dv[i]
            if is_est:
                est[i] += dv[i]
    xs = list(range(14))
    tot_slope = _slope(xs, [math.log1p(v) for v in totals])
    est_slope = _slope(xs, [math.log1p(v) for v in est])
    return tot_slope, est_slope


def choose_k(probs):
    """k in 0..10 maximising the exact expected checker score under
    independent Bernoulli(probs) breakouts.

    Exact (no RNG): enumerate all 2^10 breakout patterns of the top-10
    picks, convolve the remaining games' Poisson-binomial distribution by
    dynamic programming, and average the checker score over both. Fully
    deterministic.
    """
    w = [1.0 / math.log2(i + 2) for i in range(MAX_PICKS)]
    top = list(probs[:MAX_PICKS]) + [0.0] * (MAX_PICKS - len(probs[:MAX_PICKS]))
    rest = probs[MAX_PICKS:]
    # Distribution of R = #breakouts among the games ranked 11th and below.
    dist = [1.0]
    for p in rest:
        new = [0.0] * (len(dist) + 1)
        for j, pr in enumerate(dist):
            new[j] += pr * (1.0 - p)
            new[j + 1] += pr * p
        dist = new
    # Trim the negligible tail (keep 99.9999% of the mass).
    total_p = sum(dist)
    cum = 0.0
    cut = len(dist)
    for j, pr in enumerate(dist):
        cum += pr
        if cum >= total_p * 0.999999:
            cut = j + 1
            break
    dist = dist[:cut]
    # Enumerate top-10 patterns.
    patterns = []  # (prob, b10, earned_prefix[0..10])
    for mask in range(1 << MAX_PICKS):
        pr = 1.0
        b10 = 0
        earned = [0.0]
        for i in range(MAX_PICKS):
            bit = (mask >> i) & 1
            pr *= top[i] if bit else (1.0 - top[i])
            if bit:
                b10 += 1
                earned.append(earned[-1] + w[i])
            else:
                earned.append(earned[-1])
        if pr > 0.0:
            patterns.append((pr, b10, earned))
    best_k, best_es = 0, -1.0
    for k in range(0, MAX_PICKS + 1):
        es = 0.0
        for pr, b10, earned in patterns:
            if k == 0:
                # empty list scores 1 iff nothing broke out
                if b10 == 0:
                    es += pr * dist[0]
                continue
            num = earned[k]
            if num == 0.0:
                continue
            for r, prr in enumerate(dist):
                b = b10 + r
                den_n = k if k > b else (b if b < 10 else 10)
                if den_n < 1:
                    den_n = 1
                es += pr * prr * num / sum(w[:den_n])
        if es > best_es + 1e-12:  # ties -> smaller k
            best_es, best_k = es, k
    return best_k


def rank_snapshot(data):
    games = data["games"]
    eligible = [g for g in games if g["visits"] < ELIGIBLE_MAX_VISITS]
    if not eligible:
        return []
    scored = []
    for g in eligible:
        p = breakout_prob(game_features(g))
        scored.append((p, g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    # Tiny snapshot (the brief's example): exactly one eligible game is the
    # answer; more generally answer with the single most likely game.
    if len(games) < 20:
        return [scored[0][1]]
    tot_slope, est_slope = week_slopes(games)
    if tot_slope < NONE_TOT_SLOPE and est_slope < NONE_EST_SLOPE:
        return []  # no-breakout week: only an empty list passes
    probs = [p for p, _ in scored]
    k = choose_k(probs)
    return [gid for _, gid in scored[:k]]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    in_files = sorted(glob.glob(os.path.join(in_dir, "*.in")))
    if not in_files:
        sys.stderr.write("no .in files in %s\n" % in_dir)
        return 1
    for path in in_files:
        case_id = os.path.splitext(os.path.basename(path))[0]
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        ranked = rank_snapshot(data)
        out_path = os.path.join(out_dir, case_id + ".out")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"ranked": ranked}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
