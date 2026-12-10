# Insider-Buying AI Stock Picker

A paper-trading experiment that adds an AI filter on top of my
[insider-buying tracker](https://github.com/miless916/insider-tracker).
Twice a week, Claude, ChatGPT and Gemini each pick one stock from the latest
open-market insider purchases. Each pick becomes a $1,000 paper position that is
held for three months and compared against simple controls.

**The question:** does an LLM reading fundamentals and price data pick better
insider-buying stocks than a mechanical rule or a coin flip?

## Results so far

Updated automatically after every run.

<!-- RESULTS:START -->
![Performance](charts/performance.png)

| Strategy | Picks | Closed | Return on capital | Avg return / pick | Hit rate | Avg vs SPY | Beat SPY | Avg vs basket | Beat basket |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Claude** | 1 | 0 | -0.2% | -0.2% | 0% | -0.7% | 0% | -3.9% | 0% |
| **Gemini** | 1 | 0 | +12.0% | +12.0% | 100% | +11.5% | 100% | +8.3% | 100% |
| Finalists_EW | 1 | 0 | +3.7% | +3.7% | 100% | +3.2% | 100% | – | – |
| Random | 1 | 0 | +12.0% | +12.0% | 100% | +11.5% | 100% | +8.3% | 100% |
| SPY | 1 | 0 | +0.5% | +0.5% | 100% | – | – | -3.2% | 0% |
| IWM | 1 | 0 | +0.4% | +0.4% | 100% | -0.1% | 0% | -3.3% | 0% |

*As of the 2026-12-10 close. Open positions are marked to market. "Basket" is Finalists_EW, all 3 finalists in equal weight. "vs" columns compare picks made on the same day. Hit rate is the share of picks with a positive return.*

Every pick and its return: [RESULTS.md](RESULTS.md).
<!-- RESULTS:END -->

**How to read it.** Each AI's pick is compared with the SPY and finalist-basket picks made on the same day. "Beat basket" is the clearest test of whether the final AI step adds anything. With two picks a week, expect dozens of picks, roughly six months in, before the differences mean much.

## How it works

The GitHub Action runs every weekday after the close. On **Mondays and
Thursdays** it makes new picks. Every day it marks all open positions to market
and closes any that have reached the three-month hold.

| Stage | Who | What happens |
|---|---|---|
| 1. Screen | Code | Takes insider buys filed in the last 7 days from `insider_buys.csv`. Keeps the stronger signals: opportunistic trades (Cohen, Malloy & Pomorski 2012), cluster buys, or purchases by the CEO/CFO, each at least $100K. Groups them by ticker, scores them, then drops anything under a $300mm market cap or $2mm of average daily dollar volume. Tickers already held are skipped. Up to 12 candidates move on. |
| 2. Shortlist | Claude | Reads the candidate table (insider activity, returns, valuation, leverage) and picks 3 finalists, with a reason for each. |
| 3. Pick | Claude, ChatGPT, Gemini | Each model gets the same data on the 3 finalists and picks one. It returns a ticker, a 1–10 confidence, a short thesis and what would make it wrong. The models are told to use only the data provided. |
| 4. Paper trade | Code | Opens $1,000 positions at that day's close, held 91 days. |

### Strategies tracked

| Strategy | What it buys on each pick day |
|---|---|
| Claude / ChatGPT / Gemini | The model's one pick |
| Finalists_EW | All 3 finalists, $333 each (tests whether the final AI step adds anything) |
| Random | One finalist chosen at random, seeded by the date so it can be reproduced |
| SPY, IWM | The S&P 500 and Russell 2000 ETFs (market and small-cap benchmarks) |

## Output files

| File | Contents |
|---|---|
| `positions.csv` | Every paper position: entry and exit price and date, and return |
| `portfolio_daily.csv` | Each strategy's invested capital, current value and return, by day |
| `picks_log.csv` | One row per pick day: finalists, each AI's pick and confidence, the random pick |
| `picks/YYYY-MM-DD.md` | That day's full write-up: each AI's thesis, the finalists, and the candidate table |
| `RESULTS.md`, `charts/performance.png` | The leaderboard, the performance chart and every pick's return, rebuilt by `report.py` after each run |

## Running it

```powershell
pip install -r requirements.txt
python insider_ai_picker.py
```

API keys come from environment variables or a `.env` file (`ANTHROPIC_API_KEY`,
`OPENAI_API_KEY`, `GEMINI_API_KEY`). Other options:

| Variable | Effect |
|---|---|
| `FORCE_PICK=1` | Make picks today even if it isn't Monday or Thursday (also a checkbox on the manual Actions run) |
| `MOCK_AI=1` | Replace the AI calls with fixed stand-ins, to test the pipeline without API keys |
| `INSIDER_CSV` | A different path or URL for the insider data |

Models: `claude-sonnet-5-5`, `gpt-5.4` and `gemini-flash-latest`.

## Caveats
- **Claude chooses the finalists and also competes in the final pick.** Finalists_EW and Random measure the final step fairly, but the shortlist itself is Claude's.
- **Positions overlap.** With two pick days a week and a three-month hold, about 26 positions per strategy are open at once. Returns are on total capital deployed.
- **Fundamental data comes from Yahoo Finance via yfinance** and can be missing or stale.
- **No transaction costs or slippage.** Entry is at the closing price.

## History
This repo started as a daily challenge (Sept–Dec 2026) in which each AI picked
5 stocks to hold for one day. That code and its logs are in [`archive/`](archive/).

---
*Paper portfolio for a student project. Not investment advice.*
