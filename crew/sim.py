"""One simulation engine for the freedom and strategist agents: random futures month by month, and a plan walked through each.

The market
* With crew/market/returns.json (real monthly returns of US stocks, bonds and T-bills since the late 1980s, kept by the market
  agent): a stationary block bootstrap (Politis & Romano 1994). A future is built from blocks of consecutive real months: a block
  starts at a random month and its length is geometric with mean MEAN_BLOCK (12) months, wrapping round the end of the history.
  The three markets are always taken from the same months, so their correlations are kept, and a crash stays a run of bad months
  instead of being scattered. On average a drawn month is any history month with equal chance, so the mean is the history's mean.
  The pot that is invested follows the stocks; cash follows the T-bills; card debt shrinks with that month's inflation.
* Without it: the companion app's lognormal assumption, 5% a year after inflation and 15% yearly swings (monthly log-returns with
  mu = ln(1.05)/12 - 0.15^2/24 and sd = 0.15/sqrt(12)); cash earns nothing after inflation; debt is not deflated. `method` says so.

His money, in real terms (income keeps up with inflation, so the plan is in today's dirhams)
* each month he keeps the average saving s; his spending that month is his average month times one of his own month-to-month ratios
  (crew.series.spend_ratios, drawn at random), so s moves by what that month cost above or below his average;
* card debt (per card, costliest first) grows each month by its own observed cost ratio over the last 12 months / 12 until paid;
* in the strategist's futures, each month has a 3% chance (SHOCK_P) of an emergency costing one extra month of spending;
* a month he cannot cover from cash goes on the costliest card (the borrowed amount then costs that card's rate and is paid first);
  with no card that costs interest there is no rate to use (none is invented), so such borrowing is counted interest-free, and
  `method` says so: months later for a spend beyond his cash are then a lower bound. Every borrowing is counted as a breach.

A plan decides where each month's money goes: every card's interest first (so no balance grows), then `share` of what is left on
top to the cards (costliest first), then the cash cushion up to its target, then the rest is invested (or kept in cash). A plan with
`whole` invests nothing in a month that still paid a card or a pot (the app's 'fill months' rule, so freedom keeps the app's answer).
A plan with `fixed` (his own plan, 'yours') invests that amount a month, or what is left after spending and the cards' interest when
that is less, and keeps the rest in cash; nothing goes on the cards beyond their interest.

Common random numbers: a batch of futures is drawn once from a seeded generator and every plan is walked through the same futures,
so the difference between two plans is the plans, not the luck of the draw.
"""
import math
import random

RETURNS = "crew/market/returns.json"
FALLBACK_RET, FALLBACK_VOL = 0.05, 0.15
MEAN_BLOCK = 12
MAX_MONTHS = 540                  # 45 years: a future still short of the target then never reached it
SHOCK_P = 0.03
BREACH_MONTHS = 120               # breaches are counted over the first 10 years
INF = float("inf")


class Market:
    def __init__(self, rows=None, ret=FALLBACK_RET, vol=FALLBACK_VOL, source=None, at=None):
        rows = [r for r in rows or [] if isinstance(r, dict)]
        self.ret, self.vol = ret, vol
        if rows:
            self.kind = "bootstrap"
            self.n = len(rows)
            gs = [1.0 + float(r["stocks"]) for r in rows]
            gc = [1.0 + float(r["cash"]) for r in rows]
            gd = [1.0 / (1.0 + float(r["infl"])) for r in rows]
            self._gs, self._gc, self._gd = gs + gs, gc + gc, gd + gd
            self.span = (rows[0].get("m"), rows[-1].get("m"))
            self.ident = "boot:%s:%s:%d:%s" % (self.span[0], self.span[1], self.n, at or "")
        else:
            self.kind = "lognormal"
            self.n = 0
            self.span = None
            self.ident = "logn:%g:%g" % (ret, vol)
        self.source = source or []

    def method(self):
        if self.kind == "bootstrap":
            return ("real monthly returns of US stocks (S&P 500 index fund), T-bills and US inflation from %s to %s (%d months), "
                    "redrawn in blocks of about %d months (stationary block bootstrap), so crashes and good runs are kept"
                    % (self.span[0], self.span[1], self.n, MEAN_BLOCK))
        return ("no market history kept yet: the companion app's assumption of %d%% a year after inflation with %d%% yearly swings"
                % (round(self.ret * 100), round(self.vol * 100)))

    def extend(self, f, months):
        """Add `months` more months to the future f (in place), continuing its current block."""
        rng = f.rng
        if self.kind == "lognormal":
            mu = math.log(1 + self.ret) / 12 - (self.vol ** 2) / 24
            sd = self.vol / math.sqrt(12)
            if sd == 0:
                f.gs += [math.exp(mu)] * months
            else:
                g, e = rng.gauss, math.exp
                f.gs += [e(g(mu, sd)) for _ in range(months)]
            f.gc += [1.0] * months
            f.gd += [1.0] * months
            return
        n, q = self.n, math.log(1 - 1.0 / MEAN_BLOCK)
        rr, rf, lg = rng.randrange, rng.random, math.log
        got = 0
        while got < months:
            if f.left <= 0:                       # a new block: a random month, a geometric length (mean MEAN_BLOCK)
                f.pos, f.left = rr(n), 1 + int(lg(1.0 - rf()) / q)
            ln = min(f.left, n, months - got)
            a = f.pos
            f.gs += self._gs[a:a + ln]
            f.gc += self._gc[a:a + ln]
            f.gd += self._gd[a:a + ln]
            f.pos, f.left, got = (a + ln) % n, f.left - ln, got + ln


def load_market(store):
    doc = store.get(RETURNS)
    if isinstance(doc, dict) and isinstance(doc.get("months"), list) and len(doc["months"]) >= 24:
        try:
            return Market(doc["months"], source=doc.get("source"), at=doc.get("at"))
        except (KeyError, TypeError, ValueError):
            pass
    return Market()


class World:
    """His numbers for one simulation: invested V0, cash C0, average month of spending S, average saving s, the target, card debts
    [(owed, monthly rate)] costliest first, his month-to-month spending ratios (or None) and the emergency chance."""
    __slots__ = ("V0", "C0", "S", "s", "target", "debts", "ratios", "shock_p", "borrow")

    def __init__(self, V0, C0, S, s, target, debts=(), ratios=None, shock_p=0.0):
        self.V0, self.C0, self.S, self.s, self.target = float(V0), float(C0), float(S), float(s), float(target)
        self.debts = sorted(((float(o), float(r)) for o, r in debts if o > 0), key=lambda d: -d[1])
        self.ratios = list(ratios) if ratios else None
        self.shock_p = shock_p
        self.borrow = self.debts[0][1] if self.debts else 0.0


class Plan:
    __slots__ = ("id", "name", "share", "cushion", "invest", "count_cash", "whole", "excess", "fixed")

    def __init__(self, id, name, share=1.0, cushion=0.0, invest=True, count_cash=True, whole=False, excess=True, fixed=None):
        self.id, self.name, self.share, self.cushion = id, name, float(share), float(cushion)
        self.invest, self.count_cash, self.whole, self.excess = invest, count_cash, whole, excess
        self.fixed = None if fixed is None else max(0.0, float(fixed))


FIRST, MORE = 48, 48              # a future is drawn 4 years at a time, only as far as some plan needs it


class Future:
    """One random future: the market's months (stock and cash growth factors, debt deflators), his spending ratio each month and
    the months with an emergency. It is drawn lazily from its own generator, so it is the same whichever plan walks it first."""
    __slots__ = ("market", "ratios", "rng", "gs", "gc", "gd", "rs", "sh", "pos", "left")

    def __init__(self, market, world, rng):
        self.market, self.ratios = market, world.ratios
        self.rng = random.Random(rng.getrandbits(64))
        self.gs, self.gc, self.gd = [], [], []
        self.rs = [] if world.ratios else None
        self.pos, self.left = 0, 0
        self.sh = None
        if world.shock_p > 0:
            self.sh, t, q = set(), -1, math.log(1 - world.shock_p)
            while True:
                t += 1 + int(math.log(1.0 - self.rng.random()) / q)
                if t >= MAX_MONTHS:
                    break
                self.sh.add(t)
        self.grow(FIRST)

    def grow(self, months):
        months = min(months, MAX_MONTHS - len(self.gs))
        if months <= 0:
            return
        self.market.extend(self, months)
        if self.rs is not None:
            self.rs += self.rng.choices(self.ratios, k=months)


def future(market, world, rng):
    return Future(market, world, rng)


def walk(f, w, p, oneoff=0.0, max_months=MAX_MONTHS, breach_months=BREACH_MONTHS):
    """One future under one plan. Returns (months until work optional or None, breached, months until the cards were clear or None).

    Work optional: what he owns (the invested pot, plus cash when the plan counts it) minus card debt reaches the target.
    Breached (in the first `breach_months`): he ran short of cash, i.e. something had to be borrowed: a month (an emergency month
    included) that his saving and his cash together could not pay, or a one-off spend now bigger than his cash. Having no cash
    while a card still owes, or an emergency that the month's saving pays, is not a breach."""
    gs, gc, gd, rs, sh = f.gs, f.gc, f.gd, f.rs, f.sh
    L = len(gs)
    S, s, target = w.S, w.s, w.target
    share, cushion, invest, count, whole, fixed = p.share, p.cushion, p.invest, p.count_cash, p.whole, p.fixed
    owed = [o for o, _r in w.debts] or [0.0]         # borrowing joins the costliest card (slot 0), so it is paid first
    grow = [1.0 + r for _o, r in w.debts] or [1.0 + w.borrow]
    n = len(owed)
    V, C = w.V0, w.C0 - oneoff
    breached = False
    if C < 0:
        owed[0] += -C
        C = 0.0
        breached = breach_months > 0
    D = sum(owed)
    clear = None

    def pay(amount):
        left = amount
        for i in range(n):
            if left <= 0:
                break
            if owed[i] > 0:
                q = owed[i] if owed[i] < left else left
                owed[i] -= q
                left -= q
        return amount - left

    if p.excess and C > cushion:                      # cash above the cushion at the start is used like a month's spare money
        x = C - cushion
        C = cushion
        if D > 0 and share > 0:
            x -= pay(share * x)
            D = sum(owed)
        if invest:
            V += x
        else:
            C += x
    for t in range(max_months):
        if t == L:
            f.grow(MORE)
            L = len(gs)
        V *= gs[t]
        C *= gc[t]
        x = s if rs is None else s - S * (rs[t] - 1.0)
        shock = sh is not None and t in sh
        if shock:
            x -= S
        paid = False
        if D > 0:
            d, due = gd[t], 0.0
            for i in range(n):
                o = owed[i]
                if o > 0:
                    g = o * grow[i] * d
                    if g > o:
                        due += g - o
                    owed[i] = g
            if x > 0:
                want = (x if x < due else due) + (share * (x - due) if x > due else 0.0)
                got = pay(want)
                x -= got
                paid = got > 0
            D = sum(owed)
            if D < 0.005:
                for i in range(n):
                    owed[i] = 0.0
                D = 0.0
                if clear is None:
                    clear = t + 1
        uncovered = False
        if x < 0:
            C += x
            if C < 0:
                owed[0] += -C
                D += -C
                C = 0.0
                uncovered = True
        elif x > 0 and fixed is not None:          # his own plan: a fixed amount invested (at most what is left), the rest in cash
            q = x if x < fixed else fixed
            V += q
            C += x - q
        elif x > 0:
            filled = False
            room = cushion - C
            if room > 0:
                q = x if x < room else room
                C += q
                x -= q
                filled = True
            if invest and not (whole and (paid or filled)):
                V += x
            else:
                C += x
        if uncovered and not breached and t < breach_months:
            breached = True
        if V - D + (C if count else 0.0) >= target:
            return t + 1, breached, clear
    return None, breached, clear


def merge(a, b):
    out = {int(k): int(v) for k, v in (a or {}).items()}
    for k, v in (b or {}).items():
        out[int(k)] = out.get(int(k), 0) + int(v)
    return out


def at_rank(hist, r):
    """The months of the future ranked r (0-based) once sorted; None when it falls among those that never get there."""
    seen = 0
    for k in sorted(hist):
        seen += hist[k]
        if r < seen:
            return None if k > MAX_MONTHS else k
    return None


def quantiles(hist):
    """{p10, p50, p90} over all futures (None where the quantile never gets there) and the share that gets there."""
    hist = {int(k): int(v) for k, v in (hist or {}).items()}
    n = sum(hist.values())
    if not n:
        return {"p10": None, "p50": None, "p90": None}, None
    q = {"p%d" % int(p * 100): at_rank(hist, min(n - 1, int(p * n))) for p in (0.1, 0.5, 0.9)}
    reached = sum(v for k, v in hist.items() if k <= MAX_MONTHS) / n
    return q, round(reached, 4)


def median_of(hist):
    hist = {int(k): int(v) for k, v in (hist or {}).items() if int(k) <= MAX_MONTHS}
    n = sum(hist.values())
    return at_rank(hist, n // 2) if n else None


# ---- several goals at once (the goals agent) ------------------------------------------------------------------------------------
# The same futures and the same rules for his money as `walk`, but the spare money of each month is split across five places at
# once instead of filled one after the other: the cards (on top of their interest, costliest first), the emergency cushion, the
# family fund, the wedding pot and the invested pot. Each takes its share up to what it still needs; what does not fit flows on in
# that order (cards, cushion, family, wedding, then invested; or kept in cash for a plan that says so). The cash pots earn what cash
# earns. A bad month (an emergency included) is paid from spare cash, then the cushion, the family fund and the wedding pot, and
# only then borrowed on the costliest card (a breach, as in `walk`). The wedding pot is spent in the wedding's month: whatever it
# lacks then is paid the same way, so a wedding that was not saved for runs the other pots down or is borrowed.
POTS = ("cushion", "family", "wedding")
GOALS = ("cards", "cushion", "family", "wedding", "free")


class GoalWorld:
    """His world plus the goals: the cash pots' targets and what each holds now (filled from his cash in the order cushion, family,
    wedding when not told), the wedding's month (months from now, the pot is spent then; None: no date) and the months by which
    the cards should be clear. Cash beyond what the pots hold is `extra`."""
    __slots__ = ("w", "tgt", "have", "extra", "wedding_at", "cards_by")

    def __init__(self, world, targets, have=None, wedding_at=None, cards_by=12):
        self.w = world
        self.tgt = [max(0.0, float((targets or {}).get(k) or 0)) for k in POTS]
        left, self.have = max(0.0, world.C0), []
        for k, t in zip(POTS, self.tgt):
            want = t if have is None else min(t, max(0.0, float((have or {}).get(k) or 0)))
            h = min(left, want)
            self.have.append(h)
            left -= h
        self.extra = left
        self.wedding_at = int(wedding_at) if wedding_at else None
        self.cards_by = int(cards_by)


class Split:
    """A monthly split of the spare money left after the cards' interest: shares to the cards, the cushion, the family fund and the
    wedding (the rest invested). With `fixed` (his own plan) that amount is invested first and the rest goes to the pots in order;
    with `rest_cash` what fits nowhere stays in cash; with `excess` the cash beyond the pots today is shared out like a month's
    spare money."""
    __slots__ = ("id", "name", "shares", "fixed", "rest_cash", "excess")

    def __init__(self, id, name, cards=0.0, cushion=0.0, family=0.0, wedding=0.0, fixed=None, rest_cash=False, excess=True):
        self.id, self.name = id, name
        self.shares = (float(cards), float(cushion), float(family), float(wedding))
        self.fixed = None if fixed is None else max(0.0, float(fixed))
        self.rest_cash, self.excess = rest_cash, excess


def share_out(x, sp, room_cards, rooms):
    """Pure: where x (spare money after the cards' interest) goes: (to the cards, [to the cushion, family, wedding], invested,
    kept in cash). Each place takes its share up to its room; what does not fit flows on in order."""
    if sp.fixed is not None:
        inv = x if x < sp.fixed else sp.fixed
        parts = (0.0, x - inv, 0.0, 0.0)
    else:
        sc, sk, sf, sw = sp.shares
        parts = (x * sc, x * sk, x * sf, x * sw)
        inv = x - parts[0] - parts[1] - parts[2] - parts[3]
        inv = inv if inv > 0 else 0.0
    c = parts[0] if parts[0] < room_cards else (room_cards if room_cards > 0 else 0.0)
    carry = parts[0] - c
    got = [0.0, 0.0, 0.0]
    for i in range(3):
        give = parts[i + 1] + carry
        r = rooms[i]
        q = give if give < r else (r if r > 0 else 0.0)
        got[i] = q
        carry = give - q
    if sp.rest_cash:
        return c, got, inv, carry
    return c, got, inv + carry, 0.0


def walk_goals(f, g, sp, max_months=MAX_MONTHS, breach_months=BREACH_MONTHS):
    """One future under one split. Returns ([months until each of GOALS was reached, or None], breached).

    cards: clear (0 when nothing owed); cushion, family: the pot first held its target; wedding: the pot held its target by the
    wedding's month (None when it did not, or later); free: invested + cushion + family + spare cash - card debt reached 25 x a year
    of spending. The walk ends once work optional is reached and the wedding's month has passed, or after max_months."""
    w = g.w
    gs, gc, gd, rs, sh = f.gs, f.gc, f.gd, f.rs, f.sh
    L = len(gs)
    S, s, target = w.S, w.s, w.target
    owed = [o for o, _r in w.debts] or [0.0]
    grow = [1.0 + r for _o, r in w.debts] or [1.0 + w.borrow]
    n = len(owed)
    pot, tgt = list(g.have), g.tgt
    E, V = g.extra, w.V0
    wat = g.wedding_at
    wed_open = tgt[2] > 0
    breached = False
    D = sum(owed)
    res = [0 if D <= 0 else None, None, None, None, None]
    for i in range(3):
        if tgt[i] > 0 and pot[i] >= tgt[i] - 0.5:
            res[i + 1] = 0

    def pay(amount):
        left = amount
        for i in range(n):
            if left <= 0:
                break
            if owed[i] > 0:
                q = owed[i] if owed[i] < left else left
                owed[i] -= q
                left -= q
        return amount - left

    def rooms():
        return [tgt[0] - pot[0], tgt[1] - pot[1], (tgt[2] - pot[2]) if wed_open else 0.0]

    def draw(need):
        """Pay `need` from spare cash, then the pots in order; return what is left to borrow."""
        nonlocal E
        q = E if E < need else need
        E -= q
        need -= q
        for i in range(3):
            if need <= 0:
                break
            q = pot[i] if pot[i] < need else need
            pot[i] -= q
            need -= q
        return need

    if sp.excess and E > 0:
        x, E = E, 0.0
        c, got, inv, cash = share_out(x, sp, D, rooms())
        pay(c)
        for i in range(3):
            pot[i] += got[i]
        V += inv
        E += cash
        D = sum(owed)
        if D < 0.005 and res[0] is None:
            res[0] = 0
    for t in range(max_months):
        if t == L:
            f.grow(MORE)
            L = len(gs)
        V *= gs[t]
        k = gc[t]
        E *= k
        pot[0] *= k
        pot[1] *= k
        pot[2] *= k
        x = s if rs is None else s - S * (rs[t] - 1.0)
        if sh is not None and t in sh:
            x -= S
        if D > 0:
            d, due = gd[t], 0.0
            for i in range(n):
                o = owed[i]
                if o > 0:
                    gg = o * grow[i] * d
                    if gg > o:
                        due += gg - o
                    owed[i] = gg
            if x > 0:
                x -= pay(x if x < due else due)
            D = sum(owed)
        if x > 0:
            c, got, inv, cash = share_out(x, sp, D, rooms())
            if c > 0:
                pay(c)
                D = sum(owed)
            pot[0] += got[0]
            pot[1] += got[1]
            pot[2] += got[2]
            V += inv
            E += cash
        elif x < 0:
            rest = draw(-x)
            if rest > 0:
                owed[0] += rest
                D += rest
                if t < breach_months:
                    breached = True
        if wed_open:
            if res[3] is None and pot[2] >= tgt[2] - 0.5:
                res[3] = t + 1
            if wat is not None and t + 1 >= wat:      # the wedding: the pot is spent, anything it lacks comes from the rest
                short = tgt[2] - pot[2]
                if short > 0:
                    pot[2] = 0.0
                    rest = draw(short)
                    if rest > 0:
                        owed[0] += rest
                        D += rest
                        if t < breach_months:
                            breached = True
                else:
                    E += -short
                    pot[2] = 0.0
                wed_open = False
        if D > 0 and D < 0.005:
            for i in range(n):
                owed[i] = 0.0
            D = 0.0
        if res[0] is None and D <= 0:
            res[0] = t + 1
        if res[1] is None and tgt[0] > 0 and pot[0] >= tgt[0] - 0.5:
            res[1] = t + 1
        if res[2] is None and tgt[1] > 0 and pot[1] >= tgt[1] - 0.5:
            res[2] = t + 1
        if res[4] is None and V + pot[0] + pot[1] + E - D >= target:
            res[4] = t + 1
        if res[4] is not None and (not wed_open or wat is None):
            break
    return res, breached


def first_split(g, sp):
    """Where the average month's spare money goes in the first month under the split, in AED: {cards (their interest included),
    cushion, family, wedding, invest}. Cash kept aside by a plan that keeps the rest in cash is counted under the cushion."""
    w = g.w
    x = w.s
    D = sum(o for o, _r in w.debts)
    interest = sum(o * r for o, r in w.debts)
    paid = min(max(0.0, x), interest)
    x -= paid
    rooms = [g.tgt[0] - g.have[0], g.tgt[1] - g.have[1], g.tgt[2] - g.have[2]]
    c, got, inv, cash = share_out(max(0.0, x), sp, D, rooms) if x > 0 else (0.0, [0.0, 0.0, 0.0], 0.0, 0.0)
    return {"cards": round(paid + c), "cushion": round(got[0] + cash), "family": round(got[1]), "wedding": round(got[2]),
            "invest": round(inv)}
