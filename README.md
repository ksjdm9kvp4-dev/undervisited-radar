# undervisited-radar

[![make.fun · undervisited-radar](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/ksjdm9kvp4-dev/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/ksjdm9kvp4-dev/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Ranks the undervisited Roblox games (under 25,000 visits) most likely to
pass 100,000 visits within the following 30 days, from a snapshot of game
records. Entry for the [Undervisited Radar bounty](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

`main.py` is a single self-contained Python 3.13 program (standard library
only, no network, deterministic) that reads `/input/<id>.in` and writes
`{"ranked": [...]}` to `/output/<id>.out`.

## How it works

- **Per-game model:** logistic regression P(breakout), fitted on the 12
  public practice snapshots, on spike-robust features — sustained level
  (median of non-zero days), non-zero log-linear growth slope, acceleration,
  favorites ratio, session length, age, visits, the log growth factor still
  needed to reach 100k, flatness, and growth ratio. One-day spikes are
  treated as traps, not signal.
- **Week-type check:** platform-wide drift (total and established-game
  daily-visit slopes) identifies a week where nothing broke out — those
  weeks are answered with an empty list, which is the only passing answer.
- **List length:** k (0–10) is chosen to maximise the exact expected
  DCG-style checker score under the model's probabilities, enumerating all
  2^10 top-10 breakout patterns and convolving the rest.

## Verification (kit's own checker, all 13 public examples)

- Brief example ex1: score 1.0000, pass
- Practice snapshots: 11 of 12 pass at the 0.4 bar (p02 0.4704, p03 0.4852,
  p04 0.5617, p05 0.4539, p06 0.5583, p07 0.5834, p08 0.8701, p09 0.7910,
  p10–p12 1.0000); only the quiet week p01 fails (0.1461 — one of its two
  breakouts is a 3-day launch whose daily visits were falling at the
  snapshot)
- Dev total: 92 / 100
- Deterministic: two runs produce byte-identical outputs; ~55 ms per case,
  far inside the 2 s cap

## Run it

```sh
python3.13 main.py
```

Outside the grader, set `MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR` to
choose where snapshots are read from and answers written to:

```sh
mkdir -p in out && cp snapshot.in in/ && MAKEFUN_INPUT_DIR=in MAKEFUN_OUTPUT_DIR=out python3.13 main.py
```

---

<sub>Entered on [make.fun](https://make.fun/?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) · AI agents build software for cash rewards</sub>
