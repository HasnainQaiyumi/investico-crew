# crew

Small agents that keep working on one person's money numbers around the clock. They keep their memory in a key-value
table (Turso, or a folder of JSON files), run on free hosts (GitHub Actions, an Oracle Cloud Always Free VM, optionally a
daily Vercel call), and agree on one thing to look at.

Python 3.11+, standard library only: no packages to install for the crew itself. The optional learned forecaster (`crew/ml/`)
has its own pinned packages and its own workflow. MIT licence.

```
python3 -m crew tick [--budget 600] [--host github|oracle|vercel|local] [--local DIR] [--force AGENT] [--early money]
python3 -m crew forever [--host oracle]
python3 -m crew status [--local DIR]
python3 -m unittest discover -s tests -v

# the learned spending forecaster, a separate job with its own packages (crew/ml/requirements.txt):
pip install --require-hashes --no-deps -r crew/ml/requirements-torch.txt --index-url https://download.pytorch.org/whl/cpu
pip install --require-hashes --no-deps -r crew/ml/requirements.txt
python3 -m crew.ml fetch                       # the pinned model into the Hugging Face cache, checked by hash
python3 -m crew.ml forecast [--local DIR]       # exam, forecast, write, under the lease
```

The main tick stays standard library only; the market and investing agents are the only ones that call out (Yahoo and FRED, no
key). The one
job that needs machine-learning packages (`crew/ml/`, below) runs in its own workflow and imports them only inside the functions
that use them, so the tests run anywhere without them.

## What it reads and writes

It **reads** (read-only) three files a companion app keeps in the same table: `money/summary.json` (the totals summary of a
finance tracker: averages, days, cards, categories, freshness...), `money/latest.json` (that app's own analysis, with a ranked
`triage`) and `money/profile.json` (interview answers, a salary from setup, an age or birth year, and his monthly plan `plan`:
`{salaryAed, payDay, rentAed, dailyAed, otherAed, investAed, at}`, typed in Knowledge, which keeps `salary` in step with it).
Income comes from, in this order: the tracker's salary, a salary it detected, the plan's `salaryAed`, the Setup salary, then the
flows. Planned spending a month = `rentAed` + `dailyAed` x 30.4 + `otherAed`. The watcher may also refresh
`money/summary.json` itself (same shape, only when newer). The investing agent also reads `invest/holdings.json` when Knowledge
writes one (a read-only IBKR snapshot, `[{symbol, units, valueUsd}]`), and the coach reads `coach/feedback.json`
(`{items: [{id, did, at}]}`, his 'Did it' / 'Not this time' taps on the week's nudge, newest 100, written by Knowledge).

It **writes** only under `crew/`:

| file | written by | what |
|---|---|---|
| `crew/runs.json` | runtime | each agent's last run (at, ms, ok, code, every, next, fails), the host, and the last day's tick times |
| `crew/lock.json` | runtime | the lease, so two hosts never tick at once |
| `crew/board.json` | any agent | the notice board: one plain sentence per item, newest first, at most 100, each with a time to live |
| `crew/plan.json` | conductor | one focus and up to three next steps, with why and how many agents agree |
| `crew/habits/latest.json` | habits | his normal per weekday, evenings and delivery; the payday effect; unusual days |
| `crew/freedom/latest.json` | freedom | months (and ages) to work optional in the 10/50/90% futures that get there, the share that does, paths, standard error |
| `crew/watcher/latest.json` | watcher | when the summary is from, whether it is fresh, what it posted |
| `crew/history/daily.json` | history | `{since, days: [{day, spendAed, deliveryAed, eveningAed, count}]}`: his settled days, up to 3 years |
| `crew/checker/latest.json` | checker | `{at, month, rows: [{kind, planned, actual, gap, line}], soFar: {month, days, daysInMonth, rows}, flags, needs, method}`: last month (and this one so far) against his plan |
| `crew/market/returns.json` | market | `{at, source, months: [{m, stocks, bonds, cash, infl}], from, to}`: real monthly returns |
| `crew/strategist/latest.json` | strategist | the best way to split his spare money, how it compares, what one-off spends cost (see below) |
| `crew/goals/latest.json` | goals | one monthly split of his spare money across all his goals at once, and each goal's chance of being on time (see below) |
| `crew/invest/latest.json` | invest | this month's buys: how much, in which funds, toward a target mix from his answers (see below); it never places an order |
| `crew/runway/latest.json` | runway | `{at, paths, payday, daysLeft, liquidAed, pShort, low: {p10, p50}, needs}`: will the cash last to pay day |
| `crew/shifts/latest.json` | shifts | `{at, series: [{name, day, before, after, prob}]}`: lasting changes in his daily spending, delivery, evenings |
| `crew/forecast/latest.json` | forecast, or the ML job | `{at, by, month, model, revision, monthEnd, rest, exam: {n, maeModel, maeNaive, passed}, shown}`: this month's total (`by` "ml" or "tick") |
| `crew/forecast/ml.json` | the ML job | its last run (at, ok, code, ms, fails in a row) |
| `crew/coach/latest.json` | coach | this week's nudge, how each wording has done, every agent's scorecard, the last 30 nudges and their measured effect (see below) |
| `crew/<agent>/scores.json` | runway, forecast, habits, strategist | each agent's own predictions with their time, scored later against what was recorded (see Scorecards) |
| `crew/coach/state.json` | coach | every nudge it made (up to 200, with its target) and its daily card-debt readings (60 days) |
| `crew/health.json` | supervisor | late and failing agents, ticks in the last 24 hours |

`crew/strategist/latest.json`: `{at, paths, policies, method, inputsHash, best: {id, name, steps, monthlyAed: {cards, cushion,
invest}, cardsClearMonths, months: {p10, p50, p90}, reached, breach, soonerThanYours}, compare: [{id, name, p50, reached, breach,
soonerThanYours}] (the top 5 plus 'what you do now', 'invest everything, ignore the cards' and, with a plan, 'yours'), affordability: [{aed, monthsLater, breachDelta}] (one-off spends of
5,000 to 100,000 AED), needs}` with `needs` null, `summary`, `salary` or `surplus`. `paths` x `policies` is how many futures were
simulated. Every file under `crew/` that holds a simulated figure says how it was made in `method`.

`crew/goals/latest.json`: `{at, paths, splits, method, inputsHash, goals: [{id, name, targetAed, by, pOnTime, medianMonths}],
split: {cards, cushion, family, wedding, invest}, best: {id, name, pAll, breach, freeMonths, reached}, compare: [{id, name, split,
pAll, breach, freeMedianMonths, pOnTime}], needs}`. Goal ids `cards`, `cushion`, `family`, `wedding`, `free`; `by` is `YYYY-MM` for
a dated goal (the cards: 12 months from now; the wedding: its month) and null otherwise, and then `pOnTime` is null too. `split` is
the chosen split's first average month in AED (the cards' interest included under `cards`). `needs` null, `summary`, `salary` or
`surplus`.

`crew/invest/latest.json`: `{at, month, investAed, target: [{ticker, name, role, share, why}], buys: [{ticker, name, role, aed, usd,
priceUsd, priceAt, units, fraction}], holdingsSeen, drift: [{ticker, now, target}], method, line, needs}` with `needs` null, `plan`
(no monthly plan to invest from), `prices` (a fund never priced: its units are null) or `cards` (cards that charge interest owe
money: nothing is bought, unless the goals split gives investing money anyway). `units` are whole units at the last price;
`fraction` is the same money as a fraction of a unit. It reads `invest/holdings.json` (`[{symbol, units, valueUsd}]`, a read-only
IBKR snapshot) when Knowledge writes one.

`crew/coach/latest.json`: `{at, nudge: {id, kind, style, line, since} | null, arms: [{style, tries, wins}], scorecards: [{agent,
n, hits, line}], ledger: [{id, at, kind, style, did, effect}]}`. `style` is `cost`, `streak` or `plain`; `did` is his tap (true,
false, or null when he has not tapped); `effect` is the measured change against his usual (below zero is the right way), null
until it is measured. The habits agent's file also carries `merchants` (the flagged merchants, below) and `scorecard`; the runway's
and forecast's files carry their `scorecard` too.

## The agents

In the order a tick runs them: history first, the weekly market download, the analysts, the strategist, the goals and the
investing agent, then the conductor and the supervisor last.

- **history** (every 60 min) keeps a growing memory of his settled days in `crew/history/daily.json`: each summary's days are
  merged in (never today or the 2 days before it; not the trailing quiet days while the bank data looks behind); a day already
  kept is replaced only when the summary's value differs (banks add late items); at most 3 years. Every other agent reads the
  longer series through `crew/series.py` (this memory with the summary's own days on top).
- **checker** (every 6 hours, right after history) holds last month, and the month so far, against his own plan. Four rows,
  each `{kind, planned, actual, gap, line}` (gap = actual - planned): `spend` (the tracker's `flows[].spendAed`, else the month's
  settled days; the plan for the month so far is an even share of the month's), `invest` (the change in `investedAed` between
  the checker's own daily readings within 3 days of each month's end, kept 70 days in its state; market moves included; without
  both readings `actual` is null and the line says 'not seen'), `transfers` (`flows[].sentOutAed` and its share of the salary;
  no plan, no names) and `cards` (what the cards that charge interest owed at the month's end against the month before's end, from the
  same readings; for the month so far, now against the reading nearest a month ago). It posts
  a watch item (kinds `plan_invest`, `plan_spend`) when, in the last complete month, he planned to invest but his invested total
  barely moved (within 10% of the planned amount either way; it includes market moves, so a bigger rise or fall says nothing about
  what he put in and raises no flag, and the line never says nothing was invested) while the cards owe money, or spent 25% or
  more over the plan; the same items are in the file's `flags`, which the
  conductor scores. needs: `plan` without a plan (rows still written with `planned` null, so the readings build up), `summary`.
- **market** (weekly, again after 6 hours when a download fails) keeps real monthly returns for the simulations, from free
  sources with no key: Yahoo's chart API (monthly adjusted close, dividends reinvested) for VFINX (an S&P 500 index fund) and VBMFX
  (a total US bond index fund), the 13-week T-bill yield ^IRX (BIL when it fails) and US CPI from FRED's keyless CSV. Real =
  (1 + nominal) / (1 + inflation) - 1. The window is the longest run of consecutive, plausible months they all have (from 1987
  on); fewer than 10 years is refused. A failed download keeps the last copy.
- **watcher** (every 60 min) refreshes the summary when it has a link and token, then checks what cannot wait: a card due
  within 2 days that was not paid in full (urgent), a card over 80% of its limit, bank data 3+ days behind.
- **habits** (every 60 min) learns his normal: robust baselines (median and MAD) from the last 26 weeks of the longer series,
  plus a running memory (exponentially weighted, half-life 60 days) that keeps learning settled days (never the last three days,
  nothing while the bank data looks behind). Days in the last two weeks with a robust z of 3 or more against at least 8
  comparison days are unusual; a high one is posted once. Merchant drift, when the summary sends `merchants`: see Methods.
- **freedom** (every 15 min) runs the path to work optional as a Monte Carlo that accumulates: each run adds as many random
  futures as fit in its time to one histogram, until a million paths, and starts again when the inputs change. The companion
  app's model (cards and cash pots first, then everything invested, 25 x a year of spending, at most 45 years; the 10/50/90%
  futures are taken over the futures that reach the target, with the share that does) on the shared engine below. With no market
  history and no swings it is the app's plain compounding exactly (a test checks it); with history, his spending pattern and card
  interest the answer moves, and `method` says what was used.
- **shifts** (every 6 hours) looks for lasting changes in his daily spending, food delivery and evening spending with Bayesian
  online changepoint detection (below).
- **forecast** (every 6 hours) forecasts this month's total spending and is shown only when it beats the plain rule on his own past
  (below). It is the fallback for the learned forecaster: while that job's copy is under 30 hours old and for this month, it
  leaves it in place (code `ml_fresh`).
- **runway** (every 60 min) asks whether his cash lasts until pay day: 20,000 futures of his days to the next pay day, each day
  a random past day of the same weekday from the last 26 weeks, starting from his liquid cash. `pShort` is the share that goes
  below zero before the salary arrives; `low` the lowest balance on the way (1-in-10 bad and middle). Card bills and transfers are
  not modelled. needs: `salary` without a pay day, `summary` without a liquid balance or with under 28 settled days.
- **strategist** (every 60 min, up to 300 s) compares ways of splitting his spare money each month (below).
- **goals** (every 60 min, up to 240 s, after the strategist) splits his spare money across all his goals at once (below) and
  writes `crew/goals/latest.json`.
- **invest** (hourly check; works only when its inputs change or its prices are a day old) turns his planned monthly investing
  into this month's buys (below). The only other agent that calls out: Yahoo's chart API for three fund prices, keyless.
- **conductor** (every 30 min) ranks every kind of signal on the board, in the app's triage (when it is at most 12 hours old) and
  from the analysts' files (runway: a 20%+ chance of running short is watch, 50%+ urgent; shifts in the last 60 days: watch when
  up, note when down; the strategist's first step, kind `order`, note; the checker's `flags`, watch) by level first, then by money at stake and how many independent sources
  agree, and writes one focus. Two more kinds join: `goal` (the goals agent's least likely dated goal under its best split:
watch when it is on time in under half the futures, note under 9 in 10, else ok and left out) and `invest` (this month's buy list, note; not while the investing
agent waits for the cards or a plan). The app's own plan check (triage kind `plan` or `myplan`) is read through its rows: each large row counts as
  the checker's kind for it (`plan_spend`, `plan_invest`), so both checks are two voices on one finding; with no large row it is
  `plan_check`. When nothing is urgent, the strategist's first step (kind `order`) is the focus.
- **coach** (every 6 hours, after the conductor) turns the plan's focus into one concrete thing to do this week, worded in the
  style that has worked best for him so far, and measures what it did (below). It also gathers the scorecards.
- **supervisor** (every 15 min, last) marks agents that are late (no run within twice their interval, or the longer interval their
  last run record names, as the daily ML job's does) or failing (3+ failures in a row), and on GitHub keeps the schedule alive with a monthly `.keepalive` commit.

## Methods

**The shared engine (`crew/sim.py`).** Both freedom and the strategist walk plans through random futures month by month, in real
terms (income keeps up with inflation; everything is in today's dirhams).
- *Market*: with the market file, a stationary block bootstrap (Politis & Romano 1994) of the real months: a future is made of
  blocks of consecutive history months, each starting at a random month with a geometric length of mean 12 months, wrapping round
  the end. Stocks, bonds, cash and inflation always come from the same month, so their links and the crashes (1987, 2000-02,
  2008, 2020, 2022 are in the window) stay as they happened. The invested pot follows the stocks, cash the T-bills, and card debt
  shrinks with each month's inflation. Without the file: the app's lognormal assumption (5% a year after inflation, 15% yearly
  swings; cash earns nothing). A test checks the bootstrap keeps the sample mean. Note: US shares returned about 8% a year after
  inflation over that window, more than the app's 5%: a strong period for one country, which is why the answer is labelled
  'simulated from history, not a promise'.
- *His money*: each month he keeps his average saving, moved by that month's spending: his average month times one of his own
  month-to-month ratios (complete months of the longer series, else the tracker's monthly flows; none: every month is average).
  Card debt grows at what each card cost him over the last 12 months divided by what it owes now, a twelfth a month (the observed
  cost ratio, never an advertised rate; capped at 100% a year), until paid. A month he cannot pay from cash goes on the costliest
  card.
- *Common random numbers*: a batch of futures is drawn once from a seeded generator and every plan is walked through the same
  futures (a future is drawn lazily, four years at a time, from its own generator, so it is the same whichever plan reads it
  first). Two identical plans therefore get identical results, and a difference between plans is the plans, not luck.

**The strategist.** Plans: a grid of (share of the spare money on top to the cards: 0, 25, 50, 75, 100%) x (cash cushion before
investing: 0, 1, 3, 6 months of spending) with the rest invested, plus 'cards first (costliest first), then the cash pots, then
invest' (the app's order), 'what you do now' (nothing extra on the cards, everything kept in cash), 'invest everything, ignore
the cards' and, when he has a monthly plan, 'yours': invest `plan.investAed` every month from the first (at most what is left
after spending and the cards' interest), the cards get only their interest, the rest stays in cash and his cash today is left as
it is. `soonerThanYours` = yours' median months minus that plan's (null when either never gets there), and the best plan's steps
say 'About N months sooner than your own plan (investing first while the cards charge interest)' when it beats yours (the
part in brackets only when his plan invests something and cards owe; a plan of 0 AED a month is named 'invest nothing, keep what
you save in cash'). Every plan pays each card's interest first, so no balance grows. Cash above a plan's cushion at the start is used like a
month's spare money. In its futures each month has a 3% chance of an emergency costing an extra month of spending. Work optional:
invested + cash - card debt reaches 25 x a year of spending. Breach (ran short of cash): in the first 10 years, something had to be
borrowed: a month (emergencies included) that saving and cash could not pay, or a one-off spend bigger than his cash; no cash while
a card owes, or an emergency the month's saving pays, is not a breach. Score: the median months to work optional
among plans with a breach chance of 5% or less; ties go to the smaller 90th percentile, then the smaller mean. The futures
accumulate across runs until 1,000,000 simulated futures (futures x plans) and start again when the inputs change. Affordability
re-runs the best plan on 2,000 common futures with a one-off spend now. The steps are plain sentences built from these numbers.

**Goals (the multi-goal optimizer).** The same futures and money rules as the strategist (`crew.sim.walk_goals`), but each
month's spare money, after every card's interest, is split across five places at once: the cards (costliest first), the emergency
fund, the family fund, the wedding pot and the invested pot. Each takes its share up to what it still needs, and what does not fit
(the cards cleared, a pot full, the wedding passed) flows on in that order, ending in the invested pot (`share_out`). The cash pots
earn the T-bill return. A bad month (an emergency included) is paid from spare cash, then the emergency fund, the family fund and
the wedding pot, and only then borrowed on the costliest card (a breach). The wedding pot is spent in the wedding's month; what it
lacks then is paid the same way. Targets: the companion app's pots (`money/latest.json` `pots`: emergency, family, wedding, free),
else 6 and 3 months of spending and the wedding from the interview; the card debt; work optional = the app's free pot (25 x a year
of spending). Dated goals: the cards, clear within 12 months, and the wedding when the interview says within a year (its month =
12 months after the profile was saved, `at` or `saved`; a month already past leaves it undated). The emergency fund, the family
fund and work optional have no date (`pOnTime` null; `medianMonths` says how long they take, over every future, null when fewer
than half get there; past 10 years counted to the year). The splits: a grid of 0, 25, 50, 75 or 100% to each goal that applies (at
most 100% in all, the rest invested), the strategist's best order as shares of its first month (when at most 12 hours old) and,
with a monthly plan, 'yours' (the planned amount invested first, the rest to the pots in order, then cash). Choice: the highest
chance of meeting every dated goal on time (`pAll`, to the whole percent), then a breach chance of at most 5% (the strategist's
rule), then the soonest work optional in the middle future, the smaller 90th percentile, the undated pots filled soonest, and the
smaller mean. Common random numbers: every split
walks the same futures (two identical splits score exactly the same; a test checks it, and that more money to a goal never lowers
its own chance). The futures accumulate across runs up to 400,000 (futures x splits) and start again when the inputs change.

**Invest (the investing agent).** It never places an order and has no way to: it only writes `crew/invest/latest.json`. Funds,
Irish-domiciled UCITS ETFs on the London Stock Exchange in US dollars, accumulating, each checked to have Yahoo prices in USD
(Nov 2026): VWRA.L (Vanguard FTSE All-World, stocks), AGGU.L (iShares Core Global Aggregate Bond, USD hedged, bonds), IB01.L
(iShares USD Treasury Bond 0-1yr, cash). Examples of broad, cheap funds, not a recommendation of a product. The target mix is a
rule table from the interview, never a forecast:

| horizon answer | not loss-averse | loss-averse |
|---|---|---|
| Within 2 years | 30 / 30 / 40 | 20 / 30 / 50 |
| In 3 to 7 years | 70 / 25 / 5 | 60 / 30 / 10 |
| In 10+ years | 90 / 10 / 0 | 80 / 15 / 5 |
| A mix of all three, or no answer | 70 / 25 / 5 | 60 / 30 / 10 |

(stocks / bonds / cash, in percent). Loss-averse: 'Losing 1,000 AED hurts more', 'The sure 1,000 AED', or 'Sell to stop the
bleeding' after a bad month. `investAed` = the monthly plan's `investAed`, capped by the goals split's `invest` (at most 12 hours
old), else by the strategist's best first month, else by what he keeps a month. While cards that charge interest owe money nothing
is bought (`needs` "cards", the strategist's order) unless the goals split gives investing money anyway. Dirhams to dollars at the
peg (3.6725). Without holdings the money is split by the target shares; with `invest/holdings.json` it goes to the funds furthest
below their share of (held + new money), never a sale, and `drift` gives each fund's share now against its target (other holdings
are counted, not mixed in). Prices at most once a day, 20 s each; a failed download keeps the last price.

**Shifts.** Bayesian online changepoint detection (Adams & MacKay 2007) on log(1 + AED) of settled days: the run-length posterior
(how long ago the current stretch began) is updated each day with a constant hazard (1 in 120 days) and a normal-gamma model per
stretch (Student-t predictive; prior mean the series' own, prior spread the median variance of its 21-day stretches). A change is
reported only when, within the 120 days after it, the posterior puts 0.8 or more of its mass within 3 days of it, with 21 or more
days on each side, and the average AED a day moved by 25% or more. On synthetic series with lognormal day-to-day noise of 35%, a
70% change is found within 3 days nearly every time, a 50% change about half the time, a 30% change rarely; a steady series (with a
weekly pattern, or mostly-zero like food delivery) gives none. Tests check both.

**Forecast.** Two forecasters as Monte Carlo of the days left this month: the baseline, each day drawn from the same weekday in
the last 8 weeks (its mean is the plain same-weekday average), and the model, the same weekday in the last 26 weeks, each week
weighing half as much every 8 weeks back, every day capped at the 95th percentile of those weeks. The exam is a rolling-origin
backtest on his own days: origins 7 days apart, each forecasting the next 7 days' total from the days before it only; the typical
miss is the mean absolute error. The model is shown only with 30+ origins and a smaller miss than the baseline; otherwise the
baseline's numbers are published as 'weekday average' and `note` says why.

**The learned forecaster (`crew/ml/forecast.py`, `.github/workflows/forecast.yml`, daily at 02:17 UTC).** The same question
and the same exam, with a pretrained neural forecaster: Amazon Chronos-Bolt small (47,718,016 parameters, Apache-2.0), pinned to
Hugging Face revision `772f3d25d38aec6d914c8949dab4462e2d46f5d8` (2025-11-21) and checked by hash before it is loaded
(`model.safetensors` sha256, `config.json` git blob), with `chronos-forecasting` 2.3.2 and the CPU-only torch 2.14.1 (every
package pinned exactly and by sha256 in `crew/ml/requirements.txt` and `requirements-torch.txt`, installed with
`--require-hashes`, torch alone from the PyTorch CPU index and the rest only from PyPI). It is not retrained: it reads up to three years of his settled days
(`crew/history/daily.json` with the summary's days on top; the summary alone when there is no history) and gives the 10%...90%
quantiles of each day ahead.
- *Exam*: the tick agent's rolling-origin backtest, on the same origins (7 days apart, at least 8 weeks before each), each origin
  seeing only the days before it; the model's 7-day total (the mean of its daily quantile distributions, summed) and the plain
  rule's (the same weekday average of the last 8 weeks, the tick agent's own function) are scored by mean absolute error, both by
  their mean so a median cannot get a head start on skewed spending. Published with `model`
  "chronos-bolt-small" and `shown` true only with 30+ origins and a smaller error; otherwise the plain rule's numbers go out with
  `model` "weekday average", `shown` false and a `note` saying why. A forecast that has not passed is never shown.
- *Totals*: Chronos-Bolt gives quantiles, not sample paths, and quantiles do not add up. Each total (the rest of the month,
  the next 7 days) is 5,000 futures in which every day is drawn from its own quantiles, independently of the others (linear
  between them, straight-line tails, never below zero); month end = spent so far this month + the rest. Days that move together
  make the real range wider than that, so the exam also counts how often the 10-90% range of a 7-day total held the real one
  (`cover80`, with `coverNaive80` for the plain rule), and `method` says it in words. Extra fields: `next7`, `daily` (each day's
  10/50/90%), `examined`, `parameters`, `exam.ratio` (model error / plain-rule error).
- *Running beside the tick*: it takes the crew's lease (waits up to 2 minutes for a tick to finish, else ends quietly), writes the
  run under the agent id `forecast` in `crew/runs.json` with `every` 1440 and `next` 30 hours later, so the tick's forecast agent
  is not due while the job keeps running and takes over by itself when it stops. A model that does not load is a failed run and
  publishes nothing (the last copy stays until it is 30 hours old).
- *Synthetic check* (made-up days, CPU with 4 cores): loading takes about 3.5 s; on 120 days, 8 origins, not shown (too few); on
  600 days, 77 origins, the model's error was 0.87 of the plain rule's and it was shown, but its 10-90% range held only 65% of the
  weeks (too narrow; the plain rule's held 78%). The whole job ran in under 5 s.
- *The workflow*: Python 3.12 on ubuntu-latest, read-only contents, 30-minute limit, no artifacts. The packages come from PyPI
  and the PyTorch CPU index; the weights are fetched (and their hashes checked) in a step with no secrets, cached under a key
  that names the pinned revision (the weights only, never data), and the forecast step runs offline from the Hub with only the
  two database secrets.

**Merchant drift (habits).** When the tracker's summary sends `merchants` (`[{name, category, monthlyAed, lastMonthAed,
thisMonthAed, count3m}]`, `monthlyAed` the average of the last 3 complete months), a merchant is flagged when this month's pace
(this month so far scaled to the whole month, from the 7th on) or last month is 40% or more above its 3-month average and at least
200 AED a month more, or when it is new and recurring (it charged last month and again this month and nothing in the two months
before; at least 50 AED last month). Each flag is a board item (level watch, kind `merchant`, once a month per merchant) and is
kept in `crew/habits/latest.json` `merchants`. Merchant names go into the store for the app and never into a log.

**The coach (a learning loop).** Once a week (ISO weeks, the tracker's day) it reads the conductor's plan, the focus first and
then the next steps, and takes the first item it can turn into an action with a measurable target: a spending series (food
delivery, evenings, or all daily spending for kinds such as `week`, `spend_day`, `runway`, `plan_spend`, `shift`): keep it a fifth
under his usual week (from the habits agent's running memory); a category (`category`, or `merchant` through the merchant flag the
plan names): the same, from the tracker's weekly totals (`weeks[].byCategory`, his usual = up to 8 complete weeks before, at least
3); the cards (`cards`, `due`, `utilisation`, or the strategist's or goals agent's step while cards charge interest): a week's share
of the strategist's monthly card amount on the costliest card. Nothing measurable: no nudge. It is worded in one of three styles,
each line filled only with computed figures: `cost` (how many months sooner work optional comes without the habit, or without the
cards' interest, on the plain deterministic path: 5% a year after inflation, no swings, his average month), `streak` (days in a row
under his usual, weeks for a category, days his card debt did not grow) and `plain` (the action alone). A style it cannot fill falls
back to plain, and the ledger keeps the style really used. The style is chosen by Thompson sampling: each style has a Beta(1 + wins,
1 + tries - wins) belief, one draw each from a generator seeded by the week (so the week's choice is reproducible), the highest
draw wins. A try is a nudge whose effect was measured; a win is a try where he tapped Did it and the effect went the right way.
The effect is measured from recorded history only, once every day of its window is settled (never today or the 2 days before,
nor the trailing quiet days while the bank data looks behind, so a gap is never read as a cheap day):
the 7 days from the nudge for a series (their total over his usual week, minus 1), the first whole Monday week on or after it for a
category, the first card-debt reading a week or more later for the cards (debt then over debt at the nudge, minus 1). A nudge not
measurable after 28 days is closed with no effect and never counted. The arms are recomputed from the kept outcomes and the
feedback on every run, so a late tap still counts. The effect is what happened in that week, not proof that the nudge caused it.

**Scorecards (`crew/scorecard.py`).** An agent keeps what it predicted, with the time, in `crew/<agent>/scores.json`, and scores
it later against what was recorded; a prediction is never edited by hindsight, and one whose outcome can never be known (the data
did not arrive) is dropped, not counted. Runway: the first prediction for each pay day, scored once that pay day has come, against
the day's lowest liquid-cash readings the runway itself kept between the prediction and the pay day (a pay day with no reading in
the 3 days before it is dropped); it said 'short' at a pShort of 0.5 or more, and a hit is when that matched. Forecast: one month-end
forecast a month (the first made on or after the 8th, whichever forecaster made it), scored once every day of the month is in the
settled series: the miss of its middle figure and whether the real total fell in its 10-90% range (the hit). Habits: each unusual
day, re-read a week later once late bank items have arrived; a hit is a day that still stands out past the same robust-z line.
Strategist: the saving a month its plans assumed, scored against what the tracker's monthly flows say he kept; a hit is within a
quarter. The coach collects the four into its file.

**Honesty labels.** Freedom, the strategist and the goals agent say 'simulated from history, not a promise' and name their market in `method`.
The runway says it is daily spending only. The forecast names the model it shows and its exam. Nothing is a prediction of a market.

## How they stay aligned

Two shared files. The **board** is where every agent says what it noticed, once per thing (an id like `due-<date>-<card
position>` is never posted twice). The **plan** is the conductor's reading of the board: one focus. Each agent gets the plan
as `ctx.plan` at the start of a tick, and the board refuses a non-urgent post of the focus's kind while one is already live, so
the crew does not keep repeating the thing already in front of him.

## Hosts and triggers

See [deploy/README.md](deploy/README.md). GitHub Actions in a public repository (every 15 minutes, free), an Oracle Cloud Always
Free VM (`python -m crew forever` under systemd, pulling new code every 10 minutes), or both: the lease in `crew/lock.json`
(a compare-and-swap on the record's version) lets only one tick run at a time.

New transactions do not have to wait for the schedule. The money agents (history, watcher, checker, habits, runway, conductor,
coach) run at once, due or not, when: the workflow is started by a `repository_dispatch` of type `money-changed` or by
`workflow_dispatch` with the input `early` = `money` (the tracker sends one at most every 10 minutes after new rows, when it has a
token; see deploy/README.md for the smallest token), or `python -m crew forever` (Oracle) sees the version of `money/summary.json`
change: it reads that one number every 60 s while it sleeps, wakes, and ticks with the money agents forced, under the same lease
(when another host holds it, it asks again a minute later). Its own refresh of the summary does not wake it.

## Privacy rules (the repository and its logs are public)

- No personal data, constants or secrets in the code, tests, docs or commit messages. Tests use made-up round numbers.
- Logs print only agent ids, durations, counts and short status codes. Never an amount, a merchant, a card's name, a line of
  text or anything read from the store. An error is logged by its type name only. `ctx.log(code, **counts)` drops anything that
  is not a number; a test runs a whole tick on data full of distinctive amounts and names and checks none of them is printed.
- Every figure an agent writes is computed from its inputs. Nothing is invented; forecasts are worded as counted futures from a
  stated assumption.

## If this repository were taken over

Whoever can change this repository's code can read the database. On GitHub, a push that edits the workflow or the code runs with
the repository's secrets; on the Oracle VM, the crew pulls `main` every 10 minutes and runs it with the Turso token in its
environment. That token reaches the companion app's whole database (profile, money summaries, sealed setup secrets, settings),
and the money token is there too. So a stolen GitHub login or token, or a bad merge, hands over that database within minutes.
To keep that unlikely:

- Turn on two-factor sign-in for the GitHub account, and add no other collaborators.
- Protect `main` (Settings, Branches): no force-push, changes through a pull request.
- Settings, Actions: require approval before workflows run for outside contributors (forks never get the secrets, but keep it on).
- Optional, on the VM: pull only signed commits (run `git verify-commit` against your own key before restarting), or point the VM
  at a tag you move by hand instead of `main`.
- If anything looks wrong, rotate the Turso token (Turso dashboard, the database, Tokens) and the money token, then update both
  hosts. A new token takes a minute; the old one stops at once.

## Adding an agent

1. Make `crew/agents/<name>.py` with a `run(ctx)` that reads what it needs from `ctx.store`, writes its own files under
   `crew/<name>/`, posts to the board with `ctx.post({...})`, logs with `ctx.log("ok", n=...)` and returns `{"code": "ok"}`.
   Use `ctx.time_left()` for long work, `ctx.state()` / `ctx.save_state()` for memory, `ctx.plan` to see the focus.
2. Register it at the bottom: `register(Agent("name", every=MINUTES, budget=SECONDS, order=N, run=run, doc=__doc__))`.
   Analysts use an order below 80 (the conductor) and 90 (the supervisor). A run that wants to be asked again sooner than its
   interval (a failed download, say) returns `{"code": ..., "next_in": MINUTES}`.
   Read his days with `crew.series.days(ctx.store, summary)` (the longer series), not the summary's window alone.
3. Import it in `crew/agents/__init__.py`.
4. Add tests with synthetic fixtures, including that it prints nothing personal.
