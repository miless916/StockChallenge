"""
Performance report for the insider AI picker.

Reads positions.csv and portfolio_daily.csv and writes:
  charts/performance.png   return on capital over time, one line per strategy
  RESULTS.md               the leaderboard and per-pick history
  README.md                the leaderboard and chart, between the RESULTS markers

Run after insider_ai_picker.py:  python report.py
"""

import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

POSITIONS_FILE = "positions.csv"
DAILY_FILE = "portfolio_daily.csv"
CHART_FILE = os.path.join("charts", "performance.png")
RESULTS_FILE = "RESULTS.md"
README_FILE = "README.md"
START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"

AI_SOURCES = ["Claude", "ChatGPT", "Gemini"]
CONTROLS = ["Finalists_EW", "Random", "SPY", "IWM"]
STRATEGIES = AI_SOURCES + CONTROLS

# AIs get the first three categorical hues; controls are neutral and told apart by dash pattern.
STYLE = {
    "Claude":       dict(color="#257de0", lw=2.0, ls="-"),
    "ChatGPT":      dict(color="#f47230", lw=2.0, ls="-"),
    "Gemini":       dict(color="#00b894", lw=2.0, ls="-"),
    "Finalists_EW": dict(color="#4d4d4d", lw=1.5, ls="--"),
    "Random":       dict(color="#8a8a8a", lw=1.5, ls=":"),
    "SPY":          dict(color="#222222", lw=1.2, ls="-"),
    "IWM":          dict(color="#8a8a8a", lw=1.2, ls="-."),
}
TEXT, GRID = "#333333", "#e6e6e6"


def pick_returns(positions):
    """Return per (strategy, pick_date): value-weighted across legs, so the 3-stock basket counts as one pick."""
    p = positions.copy()
    p["value_now"] = p["cost"] * (1 + p["return_pct"].fillna(0) / 100)
    g = p.groupby(["strategy", "pick_date"]).agg(cost=("cost", "sum"), value=("value_now", "sum"),
                                                 open=("status", lambda s: (s == "open").any()),
                                                 tickers=("ticker", " ".join))
    g["ret"] = (g["value"] / g["cost"] - 1) * 100
    return g.reset_index()


def leaderboard(positions, daily):
    pr = pick_returns(positions)
    wide = pr.pivot(index="pick_date", columns="strategy", values="ret")
    latest = daily[daily["date"] == daily["date"].max()].set_index("strategy") if not daily.empty else pd.DataFrame()
    rows = []
    for s in STRATEGIES:
        if s not in wide.columns:
            continue
        r = wide[s].dropna()
        row = {
            "Strategy": s,
            "Picks": len(r),
            "Closed": int((~pr[(pr["strategy"] == s)]["open"]).sum()),
            "Return on capital": latest.at[s, "return_pct"] if s in latest.index else None,
            "Avg return per pick": r.mean(),
            "Hit rate": (r > 0).mean() * 100,
        }
        for ref in ("SPY", "Finalists_EW"):
            if s != ref and ref in wide.columns:
                both = wide[[s, ref]].dropna()
                row[f"Avg vs {ref}"] = (both[s] - both[ref]).mean()
                row[f"Beat {ref}"] = (both[s] > both[ref]).mean() * 100
            else:
                row[f"Avg vs {ref}"] = row[f"Beat {ref}"] = None
        rows.append(row)
    return pd.DataFrame(rows), pr


def _pct(x, signed=True):
    if x is None or pd.isna(x):
        return "–"
    return f"{x:+.1f}%" if signed else f"{x:.0f}%"


def leaderboard_md(lb, as_of):
    head = ("| Strategy | Picks | Closed | Return on capital | Avg return / pick | Hit rate "
            "| Avg vs SPY | Beat SPY | Avg vs basket | Beat basket |\n"
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    lines = [head]
    for _, r in lb.iterrows():
        name = f"**{r['Strategy']}**" if r["Strategy"] in AI_SOURCES else r["Strategy"]
        lines.append(
            f"| {name} | {r['Picks']} | {r['Closed']} | {_pct(r['Return on capital'])} | "
            f"{_pct(r['Avg return per pick'])} | {_pct(r['Hit rate'], False)} | "
            f"{_pct(r['Avg vs SPY'])} | {_pct(r['Beat SPY'], False)} | "
            f"{_pct(r['Avg vs Finalists_EW'])} | {_pct(r['Beat Finalists_EW'], False)} |")
    note = (f"*As of the {as_of} close. Open positions are marked to market. \"Basket\" is Finalists_EW, "
            f"all 3 finalists in equal weight. \"vs\" columns compare picks made on the same day. "
            f"Hit rate is the share of picks with a positive return.*")
    return "\n".join(lines) + "\n\n" + note


def make_chart(daily):
    os.makedirs(os.path.dirname(CHART_FILE), exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": GRID, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT, "ytick.color": TEXT})
    fig, ax = plt.subplots(figsize=(8, 4), dpi=150)
    d = daily.copy()
    d["date"] = pd.to_datetime(d["date"])
    # Controls first so the AI lines sit on top.
    for s in CONTROLS + AI_SOURCES:
        sd = d[d["strategy"] == s].sort_values("date")
        if sd.empty:
            continue
        ax.plot(sd["date"], sd["return_pct"], label=s, solid_capstyle="round", **STYLE[s],
                marker="o" if len(sd) == 1 else None, markersize=4)
    ax.axhline(0, color="#bdbdbd", lw=1)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_ylabel("Return on capital deployed (%)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:+.0f}%"))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=8))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d\n%Y"))
    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index(s) for s in STRATEGIES if s in labels]
    ax.legend([handles[i] for i in order], [labels[i] for i in order], frameon=False,
              ncol=7, loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8, handlelength=2.5)
    ax.set_title("Insider AI picker: each strategy's return on capital deployed", loc="left",
                 fontsize=10, color=TEXT)
    fig.tight_layout()
    fig.savefig(CHART_FILE)
    plt.close(fig)


def history_md(pr):
    lines = ["| Pick date | Strategy | Ticker(s) | Return | Status |", "|---|---|---|---:|---|"]
    order = {s: i for i, s in enumerate(STRATEGIES)}
    pr = pr.assign(o=pr["strategy"].map(order)).sort_values(["pick_date", "o"], ascending=[False, True])
    for _, r in pr.iterrows():
        lines.append(f"| {r['pick_date']} | {r['strategy']} | {r['tickers']} | {_pct(r['ret'])} | "
                     f"{'open' if r['open'] else 'closed'} |")
    return "\n".join(lines)


def main():
    if not (os.path.exists(POSITIONS_FILE) and os.path.exists(DAILY_FILE)):
        print("No positions yet; nothing to report.")
        return
    positions = pd.read_csv(POSITIONS_FILE)
    daily = pd.read_csv(DAILY_FILE)
    if positions.empty or daily.empty:
        print("No positions yet; nothing to report.")
        return
    as_of = daily["date"].max()
    lb, pr = leaderboard(positions, daily)
    make_chart(daily)
    board = leaderboard_md(lb, as_of)

    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        f.write(f"# Results\n\n![Performance]({CHART_FILE.replace(os.sep, '/')})\n\n{board}\n\n"
                f"## Every pick\n\n{history_md(pr)}\n")

    if os.path.exists(README_FILE):
        readme = open(README_FILE, encoding="utf-8").read()
        block = (f"{START}\n![Performance]({CHART_FILE.replace(os.sep, '/')})\n\n{board}\n\n"
                 f"Every pick and its return: [RESULTS.md](RESULTS.md).\n{END}")
        if START in readme:
            readme = re.sub(re.escape(START) + r".*?" + re.escape(END), lambda _: block, readme, flags=re.DOTALL)
            with open(README_FILE, "w", encoding="utf-8") as f:
                f.write(readme)
    print(lb.round(2).to_string(index=False))
    print(f"Wrote {CHART_FILE}, {RESULTS_FILE} and the README results block")


if __name__ == "__main__":
    main()
