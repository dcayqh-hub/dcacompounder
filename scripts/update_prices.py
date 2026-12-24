#!/usr/bin/env python3
"""
Appends each trading day's closing prices to prices.json.

Runs nightly on GitHub Actions. Design rule: when in doubt, write nothing and fail loudly.
A failed run leaves the site on yesterday's prices and GitHub emails the repo owner.
A wrong price written silently is the one outcome this script exists to prevent.

Safeguards, in order:
  1. Currency - every Yahoo listing must report the currency fund.json expects (USD for the six
                  holdings, SGD for FX). Catches the GBp/EUR/CHF lines of the same funds.
  2. Overlap - Yahoo's closes are compared against every close already stored for the same
                  dates, including the IBKR-seeded history. A wrong share class, fund or venue is
                  off by a similar amount every day, so the test is the MEDIAN gap (0.5%, 0.2% FX),
                  plus how many days are outliers and whether any single day is grossly wrong.
                  One volatile day differing by ~1% is normal: IBKR stored a delayed last trade,
                  Yahoo reports the closing auction.
  3. Range - FX must sit between fund.json's min and max. Catches an inverted rate.
  4. Daily move - a close moving more than maxMove from the PRECEDING STORED close aborts the run.
  5. Finality - a bar dated D is only accepted after D 22:20 UTC (after the NYSE close and the
                  FX day roll), so a still-forming intraday price is never recorded as a close.
  6. Calendar - the LSE calendar governs. At the frontier (dates after everything stored) BTC and
                  FX carry the previous close forward only when their own later data proves D was
                  a holiday for them; if their data simply hasn't arrived yet, the date is deferred
                  to a later run. Inside a gap (see below) nothing is ever carried forward: a
                  missing BTC or FX bar there means the feed is incomplete, not that the venue was
                  closed, so the date is left for a later run instead of being guessed.

Gap backfill: candidates are any LSE date NOT ALREADY STORED, not merely dates after the last
stored one. Yahoo occasionally drops a run of LSE sessions and delivers them days later; the old
"after the last stored date" rule meant that once a later date was written those days could never
be recovered. Deferring a date no longer blocks the dates behind it.

Rows are append-only in the sense that nothing already in prices.json is ever rewritten; dates may
now be filled in out of order.
"""
import datetime as dt
import json
import math
import statistics
import sys
from pathlib import Path

import yfinance as yf

ROOT = Path(__file__).resolve().parent.parent
FUND = json.loads((ROOT / "fund.json").read_text())
PRICES_PATH = ROOT / "prices.json"
PRICES = json.loads(PRICES_PATH.read_text())
CLOSES = PRICES["closes"]

FINAL_AFTER_UTC = dt.time(22, 20)
# Wrong-instrument detection. A wrong share class, fund or venue is off by a similar
# amount EVERY day, so the median gap is the discriminating statistic. Two honest feeds
# disagreeing on one volatile day (IBKR records a delayed last trade, Yahoo the closing
# auction) leaves the median near zero, so a single outlier is reported, not fatal.
OVERLAP_TOL = 0.01 # a single day past this is counted as an outlier
OVERLAP_TOL_FX = 0.005
MEDIAN_LIMIT = 0.005 # persistent offset => not the same instrument
MEDIAN_LIMIT_FX = 0.002
OUTLIER_SHARE = 0.25 # at most this fraction of overlapping days may be outliers
GROSS_LIMIT = 0.10 # no single day may ever be off by this much
LOOKBACK_DAYS = 35

def fail(msg):
    print(f"\nERROR: {msg}\nNothing was written. The site keeps its previous prices.")
    sys.exit(1)

def fetch(symbol, expect_ccy, start):
    t = yf.Ticker(symbol)
    h = t.history(start=start.isoformat(), interval="1d",
                  auto_adjust=False, actions=False, prepost=False)
    if h is None or h.empty:
        fail(f"{symbol}: Yahoo returned no data")
    meta = t.history_metadata or {}
    ccy = meta.get("currency")
    if ccy != expect_ccy:
        fail(f"{symbol}: Yahoo reports currency {ccy!r}, expected {expect_ccy!r}. "
             f"This is the wrong listing for this holding.")
    out = {}
    for ts, row in h.iterrows():
        c = row.get("Close")
        if c is None or (isinstance(c, float) and math.isnan(c)) or c <= 0:
            continue
        out[ts.date().isoformat()] = round(float(c), 6)
    print(f" {symbol:<8} {ccy} {meta.get('fullExchangeName') or meta.get('exchangeName') or '?':<14}"
          f" {len(out)} bars, latest {max(out) if out else '-'}")
    return out

def is_final(date_str, now):
    d = dt.date.fromisoformat(date_str)
    return now >= dt.datetime.combine(d, FINAL_AFTER_UTC, tzinfo=dt.timezone.utc)

def preceding_row(date_str):
    """The stored row for the most recent date before date_str, or None."""
    earlier = [d for d in CLOSES if d < date_str]
    return CLOSES[max(earlier)] if earlier else None

def compare(key, fetched, tol, median_limit):
    """Compare fetched closes against stored ones. Returns (line, fatal_reason_or_None)."""
    pairs = [(d, v, CLOSES[d][key]) for d, v in fetched.items()
             if d in CLOSES and CLOSES[d].get(key) is not None]
    if not pairs:
        return f" {key:<5} no overlapping dates to check", None
    diffs = {d: abs(v / stored - 1) for d, v, stored in pairs}
    median = statistics.median(diffs.values())
    outliers = sorted(d for d, g in diffs.items() if g > tol)
    worst_d = max(diffs, key=diffs.get)
    worst = diffs[worst_d]
    line = (f" {key:<5} {len(pairs):>2} days median {median:>6.3%} worst {worst:>6.3%}"
            f" on {worst_d} outliers {len(outliers)}")
    if outliers:
        line += " (" + ", ".join(outliers[:4]) + (", ..." if len(outliers) > 4 else "") + ")"

    if median > median_limit:
        return line, (f"{key}: median gap {median:.2%} across {len(pairs)} days, above "
                      f"{median_limit:.1%}. A consistent offset means this is not the same "
                      f"instrument — check the Yahoo symbol in fund.json.")
    if len(outliers) > max(1, OUTLIER_SHARE * len(pairs)):
        return line, (f"{key}: {len(outliers)} of {len(pairs)} days differ by more than "
                      f"{tol:.1%}. Too many to be feed noise.")
    if worst > GROSS_LIMIT:
        v = fetched[worst_d]
        return line, (f"{key} on {worst_d}: Yahoo {v} vs stored {CLOSES[worst_d][key]} "
                      f"({worst:.1%} apart). Too large to accept.")
    return line, None

def main():
    now = dt.datetime.now(dt.timezone.utc)
    frontier = max(CLOSES)
    start = max(dt.date.fromisoformat(min(CLOSES)),
                dt.date.fromisoformat(frontier) - dt.timedelta(days=LOOKBACK_DAYS))
    print(f"Stored closes run to {frontier}. Fetching from {start}. Now {now:%Y-%m-%d %H:%M} UTC.\n")

    instruments = FUND["instruments"]
    fxspec = FUND["fx"]
    data = {i["ticker"]: fetch(i["yahoo"], i["currency"], start) for i in instruments}
    data["FX"] = fetch(fxspec["yahoo"], fxspec["currency"], start)

    print("\nCross-check against stored closes:")
    problems = []
    for key, series in data.items():
        is_fx = key == "FX"
        line, bad = compare(key, series,
                            OVERLAP_TOL_FX if is_fx else OVERLAP_TOL,
                            MEDIAN_LIMIT_FX if is_fx else MEDIAN_LIMIT)
        print(line)
        if bad:
            problems.append(bad)
    if problems:
        fail("\n ".join(problems))
    print(" All symbols track the stored IBKR history. Isolated outliers above are feed\n"
          " differences (IBKR delayed last trade vs Yahoo closing auction), not mismatches.")

    lse = [i["ticker"] for i in instruments if i["calendar"] == "LSE"]
    others = [i["ticker"] for i in instruments if i["calendar"] != "LSE"] + ["FX"]
    move_limit = {i["ticker"]: i["maxMove"] for i in instruments}
    move_limit["FX"] = fxspec["maxMove"]

    # Any LSE session we do not already hold, not merely those after the frontier.
    candidates = sorted({d for t in lse for d in data[t]
                         if d not in CLOSES and is_final(d, now)})
    if candidates:
        print(f"\nCandidate dates: {', '.join(candidates)}")

    added, deferred = [], []
    for d in candidates:
        infill = d < frontier
        have = [t for t in lse if d in data[t]]
        if len(have) != len(lse):
            missing = sorted(set(lse) - set(have))
            fail(f"{d}: LSE closes present for {have} but missing for {missing}. Partial day, refusing.")
        row = {t: data[t][d] for t in lse}
        skip = False
        for k in others:
            if d in data[k]:
                row[k] = data[k][d]
            elif infill:
                # Inside a gap a missing bar means an incomplete feed, not a holiday.
                print(f" {d}: {k} missing and this date sits inside a gap. "
                      f"Not guessing a carry-forward; leaving {d} for a later run.")
                skip = True
                break
            elif any(x > d for x in data[k]):
                prev_row = preceding_row(d) or {}
                if k not in prev_row:
                    print(f" {d}: {k} closed but no earlier close to carry. Deferring {d}.")
                    skip = True
                    break
                row[k] = prev_row[k]
                row["note"] = (row.get("note", "") + f" {k} closed, previous close carried.").strip()
            else:
                print(f" {d}: {k} has no data for this date yet. Deferring {d} to a later run.")
                skip = True
                break
        if skip:
            deferred.append(d)
            continue

        prev = preceding_row(d) or {}
        for k, v in row.items():
            if k == "note":
                continue
            if k == "FX" and not (fxspec["min"] <= v <= fxspec["max"]):
                fail(f"FX on {d} is {v}, outside {fxspec['min']}-{fxspec['max']}. Rate may be inverted.")
            if prev.get(k):
                move = abs(v / prev[k] - 1)
                if move > move_limit[k]:
                    fail(f"{k} on {d}: {prev[k]} -> {v} is a {move:.1%} move, above the "
                         f"{move_limit[k]:.0%} limit. Check before accepting.")
        row["src"] = "yahoo"
        CLOSES[d] = row
        added.append(d)

    if deferred:
        print(f"\nDeferred to a later run: {', '.join(deferred)}")
    if not added:
        print("\nNo new final closes. prices.json unchanged.")
        return
    PRICES["updated"] = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    PRICES["closes"] = dict(sorted(CLOSES.items()))
    PRICES_PATH.write_text(json.dumps(PRICES, indent=1) + "\n")
    print(f"\nAdded {len(added)} day(s): {', '.join(added)}")
    for d in added:
        r = CLOSES[d]
        print(" " + d + " " + " ".join(f"{k} {r[k]}" for k in [*lse, *others]))

if __name__ == "__main__":
    main()
