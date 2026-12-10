"""
Insider-Buying AI Stock Picker
------------------------------------------------------------------------
A second filter on top of my insider-buying tracker
(https://github.com/miless916/insider-tracker). Twice a week it turns the
latest open-market insider purchases into one new paper position per AI.

Pipeline (runs every weekday after the close; picks only on PICK_WEEKDAYS):
  Stage 1 (code)   Recent insider buys -> keep the stronger signals
                   (opportunistic, cluster, or CEO/CFO; >= $100K) -> one row
                   per ticker with a score -> market-cap and liquidity screen
                   with yfinance -> top candidates.
  Stage 2 (Claude) Reads the candidate table and picks 3 finalists.
  Stage 3 (3 AIs)  Claude, ChatGPT and Gemini each get the same fundamentals
                   and price data on the 3 finalists and each picks 1.
  Stage 4 (code)   $1,000 paper position per strategy at today's close, held
                   HOLD_DAYS calendar days. Controls: equal-weight basket of
                   the 3 finalists, a random finalist, SPY and IWM.

Every run also marks all positions to market, closes positions whose hold
period is over, and writes portfolio_daily.csv.

Files written:
  positions.csv        one row per paper position (open and closed)
  portfolio_daily.csv  daily value of each strategy
  picks_log.csv        one row per pick day
  picks/YYYY-MM-DD.md  the candidates and each AI's reasoning for that day

Environment:
  ANTHROPIC_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY   (or a .env file)
  INSIDER_CSV   optional local path or URL to insider_buys.csv
  FORCE_PICK=1  pick today even if it isn't a pick day
  MOCK_AI=1     replace the AI calls with deterministic stand-ins (testing)
  RUN_DATE      optional YYYY-MM-DD override for "today" (testing)

Paper portfolio only. Not investment advice.
"""

import json
import math
import os
import random
import re
import time
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf
from dotenv import load_dotenv

load_dotenv()

# ---------------- Settings ----------------
CLAUDE_MODEL = "claude-sonnet-5-5"
OPENAI_MODEL = "gpt-5.4"
GEMINI_MODEL_PRIMARY = "gemini-flash-latest"
GEMINI_MODEL_FALLBACK = "gemini-3.6-flash"
AI_SOURCES = ["Claude", "ChatGPT", "Gemini"]

INSIDER_CSV = os.environ.get(
    "INSIDER_CSV",
    "https://raw.githubusercontent.com/miless916/insider-tracker/main/data/insider_buys.csv",
)

PICK_WEEKDAYS = {0, 3}          # Monday, Thursday
LOOKBACK_DAYS = 7               # insider filings considered on a pick day
MIN_TRADE_VALUE = 100_000       # per insider row
MAX_TRADE_VALUE = 1_000_000_000 # anything above this is treated as a data error
MIN_MARKET_CAP = 300e6
MIN_DOLLAR_VOLUME = 2e6         # 3-month average daily dollar volume
MAX_SCREENED = 30               # how many scored tickers get a yfinance check
MAX_CANDIDATES = 12             # how many go to Stage 2
N_FINALISTS = 3

POSITION_SIZE = 1000.0
HOLD_DAYS = 91                  # about 3 months
BENCHMARKS = ["SPY", "IWM"]
STRATEGIES = AI_SOURCES + ["Finalists_EW", "Random"] + BENCHMARKS

POSITIONS_FILE = "positions.csv"
POSITION_COLUMNS = ["pick_date", "strategy", "ticker", "weight", "cost", "entry_price",
                    "shares", "target_exit_date", "status", "exit_date", "exit_price",
                    "last_price", "return_pct"]
DAILY_FILE = "portfolio_daily.csv"
DAILY_COLUMNS = ["date", "strategy", "positions", "open_positions", "invested",
                 "value", "return_pct"]
PICKS_LOG_FILE = "picks_log.csv"
PICKS_LOG_COLUMNS = ["date", "n_candidates", "finalists",
                     "claude_pick", "claude_conf", "chatgpt_pick", "chatgpt_conf",
                     "gemini_pick", "gemini_conf", "random_pick"]
PICKS_DIR = "picks"

MOCK_AI = os.environ.get("MOCK_AI") == "1"
NY = ZoneInfo("America/New_York")


# ---------------- Small helpers ----------------

def _describe_exception(e):
    """The SDKs often hide the real cause behind 'Connection error'."""
    parts = [f"{type(e).__name__}: {e}"]
    cause, depth = e.__cause__, 0
    while cause is not None and depth < 5:
        parts.append(f"  caused by -> {type(cause).__name__}: {cause}")
        cause, depth = cause.__cause__, depth + 1
    return "\n".join(parts)


TRANSIENT_ERROR_KEYWORDS = ["connection", "timeout", "timed out", "503", "unavailable",
                            "overloaded", "rate limit"]


def _retry_call(fn, label, max_retries=4):
    last_error = None
    for attempt in range(1, max_retries + 1):
        try:
            return fn()
        except Exception as e:
            last_error = e
            if any(k in str(e).lower() for k in TRANSIENT_ERROR_KEYWORDS):
                wait = 5 * attempt
                print(f"  {label} transient error (attempt {attempt}/{max_retries}): {e}; retrying in {wait}s")
                time.sleep(wait)
            else:
                raise
    raise last_error


def _num(x, digits=2):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    return round(float(x), digits)


def _fmt_money(x):
    if x is None:
        return "n/a"
    for unit, div in (("bn", 1e9), ("mm", 1e6), ("K", 1e3)):
        if abs(x) >= div:
            return f"${x / div:,.1f}{unit}"
    return f"${x:,.0f}"


def _fmt(x, suffix=""):
    return "n/a" if x is None else f"{x}{suffix}"


def _extract_json(text):
    """Pull the first JSON object out of a model reply (tolerates code fences or prose)."""
    if not text:
        return None
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def today_ny():
    if os.environ.get("RUN_DATE"):
        return date.fromisoformat(os.environ["RUN_DATE"])
    return datetime.now(NY).date()


# ---------------- Stage 1: insider buys -> candidates ----------------

def load_insider_buys(today):
    df = pd.read_csv(INSIDER_CSV)
    df["filed"] = pd.to_datetime(df["filed"], errors="coerce").dt.date
    df = df[df["filed"].notna() & (df["filed"] > today - timedelta(days=LOOKBACK_DAYS))
            & (df["filed"] <= today)]
    df = df[df["ticker"].notna()].copy()
    df["ticker"] = df["ticker"].astype(str).str.strip().str.upper().str.replace(".", "-", regex=False)
    df = df[df["ticker"].str.fullmatch(r"[A-Z]{1,5}(-[A-Z])?")]

    # Data-quality screen: value must be plausible and roughly match shares x price.
    implied = df["shares"] * df["avg_price"]
    df = df[(df["value"] >= MIN_TRADE_VALUE) & (df["value"] <= MAX_TRADE_VALUE)]
    implied = implied.loc[df.index]
    df = df[implied.isna() | ((df["value"] / implied).between(0.5, 2.0))]

    # Signal screen: opportunistic, clustered, or the CEO/CFO.
    strong = ((df["trade_type"] == "opportunistic") | (df["cluster"] == "yes")
              | df["role_group"].isin(["1 CEO", "2 CFO"]))
    return df[strong].copy()


def score_tickers(buys):
    """One row per ticker. The score is a simple, transparent ranking - the AIs do the judgment."""
    rows = []
    for ticker, g in buys.groupby("ticker"):
        total = g["value"].sum()
        n_insiders = g["insider"].nunique()
        opportunistic = (g["trade_type"] == "opportunistic").any()
        cluster = (g["cluster"] == "yes").any() or n_insiders >= 2
        ceo_cfo = g["role_group"].isin(["1 CEO", "2 CFO"]).any()
        stake = pd.to_numeric(g["stake_increase_pct"], errors="coerce").max()
        stake = 0.0 if pd.isna(stake) else float(stake)
        score = (math.log10(total) - 5            # $100K -> 0, $1mm -> 1, $10mm -> 2
                 + 1.5 * opportunistic + 1.0 * cluster + 1.0 * ceo_cfo
                 + 0.5 * min(n_insiders - 1, 3) + min(stake / 50.0, 1.0))
        roles = sorted(set(g["role_group"].dropna().str.replace(r"^\d ", "", regex=True)))
        rows.append({
            "ticker": ticker,
            "company": g["company"].iloc[0],
            "insider_total": total,
            "n_insiders": n_insiders,
            "n_trades": len(g),
            "roles": ", ".join(roles),
            "opportunistic": opportunistic,
            "cluster": cluster,
            "max_stake_increase_pct": round(stake, 1),
            "avg_insider_price": _num((g["value"].sum() / g["shares"].sum()) if g["shares"].sum() else None),
            "last_trade_date": str(g["trade_date"].max()),
            "score": round(score, 2),
        })
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True)


def get_metrics(ticker):
    """Basic market and fundamental data from yfinance. Returns None if the data can't be fetched."""
    try:
        t = yf.Ticker(ticker)
        hist = t.history(period="1y", auto_adjust=True)
        if hist.empty or len(hist) < 30:
            return None
        close = hist["Close"]
        price = float(close.iloc[-1])

        def ret(days):
            return _num((price / float(close.iloc[-days - 1]) - 1) * 100, 1) if len(close) > days else None

        hi, lo = float(close.max()), float(close.min())
        dollar_vol = float((hist["Close"] * hist["Volume"]).tail(63).mean())
        try:
            info = t.info or {}
        except Exception:
            info = {}
        mcap = info.get("marketCap")
        if not mcap:
            try:
                mcap = t.fast_info.get("marketCap")
            except Exception:
                mcap = None
        return {
            "price": _num(price),
            "last_bar": str(hist.index[-1].date()),
            "market_cap": mcap,
            "avg_dollar_volume_3m": dollar_vol,
            "sector": info.get("sector"),
            "industry": info.get("industry"),
            "return_1m_pct": ret(21),
            "return_3m_pct": ret(63),
            "return_6m_pct": ret(126),
            "pct_of_52w_range": _num((price - lo) / (hi - lo) * 100, 0) if hi > lo else None,
            "pct_below_52w_high": _num((1 - price / hi) * 100, 1),
            "trailing_pe": _num(info.get("trailingPE"), 1),
            "forward_pe": _num(info.get("forwardPE"), 1),
            "ev_to_ebitda": _num(info.get("enterpriseToEbitda"), 1),
            "price_to_book": _num(info.get("priceToBook"), 2),
            "debt_to_equity": _num(info.get("debtToEquity"), 0),
            "free_cash_flow": info.get("freeCashflow"),
            "revenue_growth_pct": _num(info.get("revenueGrowth") * 100, 1) if info.get("revenueGrowth") is not None else None,
            "profit_margin_pct": _num(info.get("profitMargins") * 100, 1) if info.get("profitMargins") is not None else None,
        }
    except Exception as e:
        print(f"  {ticker}: yfinance failed ({type(e).__name__}: {e}), skipping")
        return None


def build_candidates(today, held):
    buys = load_insider_buys(today)
    print(f"Stage 1: {len(buys)} strong insider buys filed in the last {LOOKBACK_DAYS} days")
    scored = score_tickers(buys)
    if scored.empty:
        return []
    scored = scored[~scored["ticker"].isin(held)]
    print(f"  {len(scored)} tickers after removing ones already held; screening up to {MAX_SCREENED}")

    candidates = []
    for _, row in scored.head(MAX_SCREENED).iterrows():
        m = get_metrics(row["ticker"])
        if m is None:
            continue
        if not m["market_cap"] or m["market_cap"] < MIN_MARKET_CAP:
            print(f"  {row['ticker']}: market cap {_fmt_money(m['market_cap'])} below floor, skipping")
            continue
        if m["avg_dollar_volume_3m"] < MIN_DOLLAR_VOLUME:
            print(f"  {row['ticker']}: avg dollar volume {_fmt_money(m['avg_dollar_volume_3m'])} below floor, skipping")
            continue
        candidates.append({**row.to_dict(), **m})
        if len(candidates) >= MAX_CANDIDATES:
            break
    print(f"  {len(candidates)} candidates passed the screens")
    return candidates


def describe_candidate(c, full=False):
    lines = [
        f"{c['ticker']} - {c['company']} ({c.get('sector') or 'sector n/a'}"
        + (f" / {c['industry']}" if full and c.get("industry") else "") + ")",
        f"  Insider buying: {_fmt_money(c['insider_total'])} across {c['n_trades']} trade(s) by "
        f"{c['n_insiders']} insider(s) [{c['roles']}]; opportunistic={c['opportunistic']}, "
        f"cluster={c['cluster']}, largest stake increase {c['max_stake_increase_pct']}%, "
        f"avg insider price ${c['avg_insider_price']}, last trade {c['last_trade_date']}",
        f"  Price ${c['price']} | market cap {_fmt_money(c['market_cap'])} | "
        f"returns 1m {_fmt(c['return_1m_pct'], '%')}, 3m {_fmt(c['return_3m_pct'], '%')}, "
        f"6m {_fmt(c['return_6m_pct'], '%')} | {_fmt(c['pct_below_52w_high'], '%')} below 52w high",
        f"  P/E {_fmt(c['trailing_pe'])} (fwd {_fmt(c['forward_pe'])}) | EV/EBITDA {_fmt(c['ev_to_ebitda'])} | "
        f"P/B {_fmt(c['price_to_book'])} | debt/equity {_fmt(c['debt_to_equity'], '%')}",
    ]
    if full:
        lines.append(
            f"  Free cash flow {_fmt_money(c['free_cash_flow'])} | revenue growth {_fmt(c['revenue_growth_pct'], '%')} | "
            f"profit margin {_fmt(c['profit_margin_pct'], '%')} | avg daily $ volume {_fmt_money(c['avg_dollar_volume_3m'])}"
        )
    return "\n".join(lines)


# ---------------- AI calls ----------------

def ask_claude(prompt):
    from anthropic import Anthropic

    client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"].strip(), timeout=300.0)
    kwargs = dict(model=CLAUDE_MODEL, max_tokens=16000,
                  messages=[{"role": "user", "content": prompt}])
    try:
        # Server-side fallback: if Sonnet 5.5 declines, the API retries on a fallback model.
        response = client.beta.messages.create(
            betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs)
    except TypeError:
        # Older SDK without the fallbacks parameter.
        response = client.messages.create(**kwargs)
    if response.stop_reason == "refusal":
        raise RuntimeError(f"Claude declined: {getattr(response, 'stop_details', None)}")
    return "".join(b.text for b in response.content if b.type == "text")


def ask_chatgpt(prompt):
    from openai import OpenAI

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"].strip(), timeout=300.0)
    base = dict(model=OPENAI_MODEL, messages=[{"role": "user", "content": prompt}],
                # Reasoning tokens count against this limit; a small limit can leave no room
                # for the visible answer, which comes back empty.
                max_completion_tokens=32000)

    def _call():
        try:
            response = client.chat.completions.create(
                **base, response_format={"type": "json_object"}, reasoning_effort="medium")
        except Exception as e:
            if getattr(e, "status_code", None) != 400:
                raise
            print(f"  ChatGPT rejected JSON mode / reasoning_effort ({e}); retrying without them")
            response = client.chat.completions.create(**base)
        choice = response.choices[0]
        text = choice.message.content
        if not text:
            usage = getattr(response, "usage", None)
            raise RuntimeError(f"ChatGPT returned no text (finish_reason={choice.finish_reason}, usage={usage})")
        return text

    return _retry_call(_call, "ChatGPT")


def ask_gemini(prompt):
    from google import genai

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"].strip())
    last_error = None
    for model_name in (GEMINI_MODEL_PRIMARY, GEMINI_MODEL_FALLBACK):
        try:
            return _retry_call(lambda: client.models.generate_content(model=model_name, contents=prompt).text,
                               f"Gemini ({model_name})")
        except Exception as e:
            last_error = e
            print(f"  Gemini {model_name} failed, trying next model")
    raise last_error


def _mock_ai(source, prompt):
    """Deterministic stand-in used when MOCK_AI=1, so the pipeline can be tested without API keys."""
    tickers = re.findall(r"^([A-Z]{1,5}(?:-[A-Z])?) - ", prompt, re.MULTILINE)
    if "finalists" in prompt:
        return json.dumps({"finalists": [{"ticker": t, "reason": "mock reason"} for t in tickers[:N_FINALISTS]]})
    idx = AI_SOURCES.index(source) % len(tickers)
    return json.dumps({"ticker": tickers[idx], "confidence": 5 + idx,
                       "thesis": f"mock thesis from {source}", "what_would_make_this_wrong": "mock risk"})


ASKERS = {"Claude": ask_claude, "ChatGPT": ask_chatgpt, "Gemini": ask_gemini}


LAST_ERROR = {}   # source -> error from the most recent call
FAILURES = {}     # source -> why it ended up with no pick today, for the write-up


def ask(source, prompt):
    if MOCK_AI:
        if os.environ.get("MOCK_FAIL") == source:
            LAST_ERROR[source] = "mock failure"
            return None
        return _mock_ai(source, prompt)
    try:
        return ASKERS[source](prompt)
    except Exception as e:
        print(f"  [{source} error]\n{_describe_exception(e)}")
        LAST_ERROR[source] = f"{type(e).__name__}: {e}"
        return None


# ---------------- Stage 2: Claude picks the finalists ----------------

def stage2_prompt(candidates, today):
    table = "\n\n".join(describe_candidate(c) for c in candidates)
    return (
        f"Today is {today}. You are screening stocks for a paper portfolio that buys at today's close "
        f"and holds for about 3 months. Every company below had open-market purchases by its own "
        f"insiders in the past week (SEC Form 4 filings). Insider purchases are a known positive "
        f"signal on average, but many of them don't work out.\n\n"
        f"Pick the {N_FINALISTS} candidates whose insider buying looks most informative and whose "
        f"price, valuation and balance sheet make a 3-month gain most likely. Weigh things like: "
        f"size of the purchase relative to the company, whether several insiders or the CEO/CFO "
        f"bought, opportunistic (non-routine) trades, buying after a price decline, valuation, and leverage.\n\n"
        f"Use only the data below. Do not assume news or facts that are not given.\n\n"
        f"CANDIDATES\n\n{table}\n\n"
        f'Respond with only a JSON object, no other text: {{"finalists": [{{"ticker": "XXX", '
        f'"reason": "one or two sentences"}}, ...]}} with exactly {N_FINALISTS} different tickers from the list.'
    )


def pick_finalists(candidates, today):
    valid = [c["ticker"] for c in candidates]
    print(f"\nStage 2: asking Claude for {N_FINALISTS} finalists from {len(valid)} candidates")
    reply = ask("Claude", stage2_prompt(candidates, today))
    parsed = _extract_json(reply) or {}
    finalists, reasons = [], {}
    for f in parsed.get("finalists", []):
        t = str(f.get("ticker", "")).upper().replace(".", "-")
        if t in valid and t not in finalists:
            finalists.append(t)
            reasons[t] = f.get("reason", "")
    if len(finalists) < N_FINALISTS:
        print(f"  Claude gave {len(finalists)} valid finalists; filling the rest by insider score")
        for t in valid:
            if len(finalists) >= N_FINALISTS:
                break
            if t not in finalists:
                finalists.append(t)
                reasons[t] = "(filled in by insider score)"
    print(f"  Finalists: {finalists}")
    return finalists, reasons


# ---------------- Stage 3: each AI picks one ----------------

def stage3_prompt(finalists, today):
    detail = "\n\n".join(describe_candidate(c, full=True) for c in finalists)
    tickers = ", ".join(c["ticker"] for c in finalists)
    return (
        f"Today is {today}. You are an equity analyst in a stock-picking challenge against two other "
        f"AI models. Each of you must buy exactly ONE of these three stocks ({tickers}) at today's "
        f"close and hold it for about 3 months. All three had open-market insider purchases in the "
        f"past week.\n\n"
        f"Do a short analysis of the data below - insider signal, momentum, valuation, balance sheet "
        f"and cash flow - and choose the one most likely to have the best return over 3 months. "
        f"Use only the data provided; do not assume news or facts that are not given.\n\n"
        f"{detail}\n\n"
        f'Respond with only a JSON object, no other text: {{"ticker": "one of {tickers}", '
        f'"confidence": an integer from 1 to 10, "thesis": "2-4 sentences", '
        f'"what_would_make_this_wrong": "1-2 sentences"}}'
    )


def get_ai_picks(finalists, today):
    prompt = stage3_prompt(finalists, today)
    valid = {c["ticker"] for c in finalists}
    picks = {}
    print("\nStage 3: each AI picks one finalist")
    retry_note = ("\n\nIMPORTANT: your previous reply could not be used. Reply with only the JSON object "
                  f"described above, and the ticker must be exactly one of: {', '.join(sorted(valid))}.")
    for source in AI_SOURCES:
        for attempt in (1, 2):
            reply = ask(source, prompt if attempt == 1 else prompt + retry_note)
            parsed = _extract_json(reply) or {}
            t = str(parsed.get("ticker", "")).upper().strip().replace(".", "-")
            if t in valid:
                break
            reason = LAST_ERROR.pop(source, None) or f"invalid reply: {str(reply)[:300]!r}"
            print(f"  {source} attempt {attempt}: no valid pick ({reason})")
            FAILURES[source] = reason
        if t not in valid:
            picks[source] = None
            continue
        FAILURES.pop(source, None)
        try:
            conf = max(1, min(10, int(parsed.get("confidence"))))
        except (TypeError, ValueError):
            conf = None
        picks[source] = {"ticker": t, "confidence": conf,
                         "thesis": parsed.get("thesis", ""),
                         "risk": parsed.get("what_would_make_this_wrong", "")}
        print(f"  {source}: {t} (confidence {conf})")
    return picks


# ---------------- Stage 4: paper positions ----------------

def load_csv(path, columns):
    if os.path.exists(path):
        df = pd.read_csv(path)
        for col in columns:
            if col not in df.columns:
                df[col] = None
        df = df[columns].copy()
        for col in ("exit_date", "status", "finalists", "random_pick"):
            if col in df.columns:
                df[col] = df[col].astype(object)
        return df
    return pd.DataFrame(columns=columns)


def latest_closes(tickers):
    """Most recent close for each ticker, as {ticker: (price, bar_date)}."""
    out = {}
    for t in sorted(set(tickers)):
        try:
            hist = yf.Ticker(t).history(period="7d", auto_adjust=False)
            if not hist.empty:
                out[t] = (float(hist["Close"].iloc[-1]), hist.index[-1].date())
        except Exception as e:
            print(f"  price fetch failed for {t}: {e}")
    return out


def open_positions(pick_date, picks, finalists, random_pick, closes):
    target = (pick_date + timedelta(days=HOLD_DAYS)).isoformat()
    legs = []
    for source in AI_SOURCES:
        if picks.get(source):
            legs.append((source, picks[source]["ticker"], 1.0))
    for t in finalists:
        legs.append(("Finalists_EW", t, 1.0 / len(finalists)))
    legs.append(("Random", random_pick, 1.0))
    for b in BENCHMARKS:
        legs.append((b, b, 1.0))

    rows = []
    for strategy, ticker, weight in legs:
        if ticker not in closes:
            print(f"  No price for {ticker}; {strategy} leg not opened")
            continue
        price = closes[ticker][0]
        cost = POSITION_SIZE * weight
        rows.append({"pick_date": pick_date.isoformat(), "strategy": strategy, "ticker": ticker,
                     "weight": round(weight, 4), "cost": round(cost, 4), "entry_price": round(price, 4),
                     "shares": round(cost / price, 6), "target_exit_date": target, "status": "open",
                     "exit_date": None, "exit_price": None,
                     "last_price": round(price, 4), "return_pct": 0.0})
    return pd.DataFrame(rows, columns=POSITION_COLUMNS)


def mark_to_market(positions, today):
    """Close positions past their hold period and write today's value for each strategy."""
    if positions.empty:
        return positions, pd.DataFrame(columns=DAILY_COLUMNS)
    open_mask = positions["status"] == "open"
    closes = latest_closes(positions.loc[open_mask, "ticker"])

    for idx in positions.index[open_mask]:
        t = positions.at[idx, "ticker"]
        if t not in closes:
            continue
        px = closes[t][0]
        # Open positions carry their current (mark-to-market) price and return.
        positions.at[idx, "last_price"] = round(px, 4)
        positions.at[idx, "return_pct"] = round((px / positions.at[idx, "entry_price"] - 1) * 100, 2) + 0.0
        if date.fromisoformat(str(positions.at[idx, "target_exit_date"])) <= today:
            positions.at[idx, "status"] = "closed"
            positions.at[idx, "exit_date"] = today.isoformat()
            positions.at[idx, "exit_price"] = round(px, 4)
            positions.at[idx, "return_pct"] = round((px / positions.at[idx, "entry_price"] - 1) * 100, 2) + 0.0
            print(f"  Closed {positions.at[idx, 'strategy']} {t} (picked {positions.at[idx, 'pick_date']}): "
                  f"{positions.at[idx, 'return_pct']:+.2f}%")

    rows = []
    for strategy in STRATEGIES:
        p = positions[positions["strategy"] == strategy]
        if p.empty:
            continue
        value = 0.0
        for _, r in p.iterrows():
            if r["status"] == "closed":
                value += r["shares"] * r["exit_price"]
            else:
                px = closes.get(r["ticker"], (r["entry_price"], None))[0]
                value += r["shares"] * px
        invested = p["cost"].sum()
        rows.append({"date": today.isoformat(), "strategy": strategy,
                     "positions": p["pick_date"].nunique(), "open_positions": int((p["status"] == "open").sum()),
                     "invested": round(invested, 2), "value": round(value, 2),
                     "return_pct": round((value / invested - 1) * 100, 2) + 0.0 if invested else None})
    return positions, pd.DataFrame(rows, columns=DAILY_COLUMNS)


# ---------------- Write-up ----------------

def write_pick_report(today, candidates, finalists, reasons, picks, random_pick):
    os.makedirs(PICKS_DIR, exist_ok=True)
    by_ticker = {c["ticker"]: c for c in candidates}
    lines = [f"# Picks for {today}", "",
             f"Paper positions of ${POSITION_SIZE:,.0f} per strategy at the {today} close, held about 3 months. "
             f"Not investment advice.", "",
             "## AI picks", "", "| AI | Pick | Confidence |", "|---|---|---|"]
    for s in AI_SOURCES:
        p = picks.get(s)
        lines.append(f"| {s} | {p['ticker'] if p else 'no valid pick'} | {p['confidence'] if p else ''} |")
    for s in AI_SOURCES:
        if not picks.get(s) and s in FAILURES:
            lines += ["", f"*{s} made no pick after two attempts: {FAILURES[s]}*"]
    lines += ["", f"Random control: **{random_pick}**", ""]
    for s in AI_SOURCES:
        p = picks.get(s)
        if p:
            lines += [f"### {s}: {p['ticker']}", "", f"**Thesis.** {p['thesis']}", "",
                      f"**What would make this wrong.** {p['risk']}", ""]
    lines += ["## Finalists (chosen by Claude)", ""]
    for t in finalists:
        lines += [f"**{t}.** {reasons.get(t, '')}", "", "```", describe_candidate(by_ticker[t], full=True), "```", ""]
    lines += ["## All candidates after the Stage 1 screens", "",
              "| Ticker | Company | Insider $ | Insiders | Roles | Opp. | Score | Mkt cap | 3m ret |",
              "|---|---|---|---|---|---|---|---|---|"]
    for c in candidates:
        lines.append(f"| {c['ticker']} | {c['company']} | {_fmt_money(c['insider_total'])} | {c['n_insiders']} | "
                     f"{c['roles']} | {'yes' if c['opportunistic'] else ''} | {c['score']} | "
                     f"{_fmt_money(c['market_cap'])} | {_fmt(c['return_3m_pct'], '%')} |")
    path = os.path.join(PICKS_DIR, f"{today}.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  Wrote {path}")


# ---------------- Main ----------------

def run_pick_day(today, positions, picks_log):
    held = set(positions.loc[positions["status"] == "open", "ticker"])
    candidates = build_candidates(today, held)
    if len(candidates) < N_FINALISTS:
        print(f"Only {len(candidates)} candidates; need {N_FINALISTS}. No picks today.")
        return positions, picks_log

    finalists, reasons = pick_finalists(candidates, today)
    final_rows = [c for c in candidates if c["ticker"] in finalists]
    picks = get_ai_picks(final_rows, today)
    random_pick = random.Random(today.isoformat()).choice(finalists)
    print(f"  Random control: {random_pick}")

    print("\nStage 4: opening paper positions at today's close")
    closes = latest_closes(finalists + BENCHMARKS)
    new = open_positions(today, picks, finalists, random_pick, closes)
    positions = pd.concat([positions, new], ignore_index=True) if not positions.empty else new
    print(new[["strategy", "ticker", "cost", "entry_price"]].to_string(index=False))

    log_row = {"date": today.isoformat(), "n_candidates": len(candidates), "finalists": " ".join(finalists),
               "random_pick": random_pick}
    for s in AI_SOURCES:
        p = picks.get(s)
        log_row[f"{s.lower()}_pick"] = p["ticker"] if p else None
        log_row[f"{s.lower()}_conf"] = p["confidence"] if p else None
    picks_log = pd.concat([picks_log, pd.DataFrame([log_row])], ignore_index=True)
    write_pick_report(today, candidates, finalists, reasons, picks, random_pick)
    return positions, picks_log


def main():
    today = today_ny()
    print(f"=== Insider AI picker: {today} ({today.strftime('%A')}) ===\n")
    positions = load_csv(POSITIONS_FILE, POSITION_COLUMNS)
    picks_log = load_csv(PICKS_LOG_FILE, PICKS_LOG_COLUMNS)

    is_pick_day = today.weekday() in PICK_WEEKDAYS or os.environ.get("FORCE_PICK") == "1"
    already = today.isoformat() in set(picks_log["date"].astype(str))
    if is_pick_day and already:
        print("Picks already made today; skipping to mark-to-market.")
    elif is_pick_day:
        spy = latest_closes(["SPY"]).get("SPY")
        if spy and spy[1] != today and not os.environ.get("RUN_DATE"):
            print(f"Latest SPY bar is {spy[1]}, not today - market closed? No picks today.")
        else:
            positions, picks_log = run_pick_day(today, positions, picks_log)
    else:
        print("Not a pick day; marking positions to market only.")

    print("\nMark to market")
    positions, daily = mark_to_market(positions, today)
    old_daily = load_csv(DAILY_FILE, DAILY_COLUMNS)
    old_daily = old_daily[old_daily["date"].astype(str) != today.isoformat()]
    all_daily = pd.concat([old_daily, daily], ignore_index=True) if not old_daily.empty else daily
    if not daily.empty:
        print(daily[["strategy", "positions", "invested", "value", "return_pct"]].to_string(index=False))

    positions[POSITION_COLUMNS].to_csv(POSITIONS_FILE, index=False)
    all_daily[DAILY_COLUMNS].to_csv(DAILY_FILE, index=False)
    picks_log[PICKS_LOG_COLUMNS].to_csv(PICKS_LOG_FILE, index=False)
    print(f"\nSaved {POSITIONS_FILE}, {DAILY_FILE}, {PICKS_LOG_FILE}")


if __name__ == "__main__":
    main()
