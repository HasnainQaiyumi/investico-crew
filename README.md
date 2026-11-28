# crew

Small agents that keep working on one person's money numbers around the clock. They keep their memory in a key-value
table (Turso, or a folder of JSON files), run on free hosts (GitHub Actions, an Oracle Cloud Always Free VM, optionally a
daily Vercel call), and agree on one thing to look at.

Python 3.11+, standard library only. No packages to install. MIT licence.

```
python3 -m crew tick [--budget 600] [--host github|oracle|vercel|local] [--local DIR] [--force AGENT]
python3 -m crew forever [--host oracle]
python3 -m crew status [--local DIR]
python3 -m unittest discover -s tests -v
```

## What it reads and writes

It **reads** (read-only) three files a companion app keeps in the same table: `money/summary.json` (the totals summary of a
finance tracker: averages, days, cards, categories, freshness...), `money/latest.json` (that app's own analysis, with a ranked
`triage`) and `money/profile.json` (interview answers, a salary from setup, an age or birth year). The watcher may also refresh
`money/summary.json` itself (same shape, only when newer).

It **writes** only under `crew/`:

| file | written by | what |
|---|---|---|
| `crew/runs.json` | runtime | each agent's last run (at, ms, ok, code, every, next, fails), the host, and the last day's tick times |
| `crew/lock.json` | runtime | the lease, so two hosts never tick at once |
| `crew/board.json` | any agent | the notice board: one plain sentence per item, newest first, at most 100, each with a time to live |
| `crew/plan.json` | conductor | one focus and up to three next steps, with why and how many agents agree |
| `crew/habits/latest.json` | habits | his normal per weekday, evenings and delivery; the payday effect; unusual days |
| `crew/freedom/latest.json` | freedom | months (and ages) to work optional in the 10/50/90% futures, paths so far, standard error |
| `crew/watcher/latest.json` | watcher | when the summary is from, whether it is fresh, what it posted |
| `crew/health.json` | supervisor | late and failing agents, ticks in the last 24 hours |

## The agents

- **watcher** (every 60 min) refreshes the summary when it has a link and token, then checks what cannot wait: a card due
  within 2 days that was not paid in full (urgent), a card over 80% of its limit, bank data 3+ days behind, unusual days.
- **habits** (every 60 min) learns his normal: robust baselines (median and MAD) from the summary's window, plus a running
  memory (exponentially weighted, half-life 60 days) that keeps learning as the window slides. Days in the last two weeks with
  a robust z of 3 or more against at least 8 comparison days are unusual; a high one is posted once.
- **freedom** (every 15 min, the long one) runs the path to work optional as a Monte Carlo that accumulates: each run adds as
  many random futures as fit in its time to one histogram, until a million paths, and starts again when the inputs change.
  Same model as the companion app (5% a year after inflation, 15% yearly swings, card debt and cash pots first), so both give
  the same middle answer.
- **conductor** (every 30 min) scores every kind of signal on the board and in the app's triage by level, money at stake and
  how many sources agree, and writes one focus.
- **supervisor** (every 15 min, last) marks agents that are late (no run within twice their interval) or failing (3+ failures
  in a row), and on GitHub keeps the schedule alive with a monthly `.keepalive` commit.

## How they stay aligned

Two shared files. The **board** is where every agent says what it noticed, once per thing (an id like `due-<date>-<card
position>` is never posted twice). The **plan** is the conductor's reading of the board: one focus. Each agent gets the plan
as `ctx.plan` at the start of a tick, and the board refuses a non-urgent post of the focus's kind while one is already live, so
the crew does not keep repeating the thing already in front of him.

## Hosts

See [deploy/README.md](deploy/README.md). GitHub Actions in a public repository (every 15 minutes, free), an Oracle Cloud Always
Free VM (`python -m crew forever` under systemd, pulling new code every 10 minutes), or both: the lease in `crew/lock.json`
(a compare-and-swap on the record's version) lets only one tick run at a time.

## Privacy rules (the repository and its logs are public)

- No personal data, constants or secrets in the code, tests, docs or commit messages. Tests use made-up round numbers.
- Logs print only agent ids, durations, counts and short status codes. Never an amount, a merchant, a card's name, a line of
  text or anything read from the store. An error is logged by its type name only. `ctx.log(code, **counts)` drops anything that
  is not a number; a test runs a whole tick on data full of distinctive amounts and names and checks none of them is printed.
- Every figure an agent writes is computed from its inputs. Nothing is invented; forecasts are worded as counted futures from a
  stated assumption.

## Adding an agent

1. Make `crew/agents/<name>.py` with a `run(ctx)` that reads what it needs from `ctx.store`, writes its own files under
   `crew/<name>/`, posts to the board with `ctx.post({...})`, logs with `ctx.log("ok", n=...)` and returns `{"code": "ok"}`.
   Use `ctx.time_left()` for long work, `ctx.state()` / `ctx.save_state()` for memory, `ctx.plan` to see the focus.
2. Register it at the bottom: `register(Agent("name", every=MINUTES, budget=SECONDS, order=N, run=run, doc=__doc__))`.
   Analysts use an order below 80 (the conductor) and 90 (the supervisor).
3. Import it in `crew/agents/__init__.py`.
4. Add tests with synthetic fixtures, including that it prints nothing personal.
