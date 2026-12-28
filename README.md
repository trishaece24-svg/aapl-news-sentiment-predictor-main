# AAPL next-day direction: price indicators vs. news sentiment

Can news sentiment help predict whether Apple's stock goes up or down tomorrow? This project builds a leakage-safe pipeline and tests it honestly.

**Short answer: no reliable evidence on the data available.** Price indicators alone and price + news both landed within noise of an always-up baseline.

## What it does
**Phase 1: price only (20 years, 2004-2024).** Technical features (moving averages, RSI, volatility, volume change), Logistic Regression and Random Forest, chronological train/test split, backtest.
Result (test 2020-09 to 2024-09): naive always-up 52.6%, Logistic Regression 51.6%, Random Forest 52.4% accuracy. Neither beat the baseline. A backtest that beat buy-and-hold (157% vs 111%) was traced to a few avoided big down days, not to real skill.

**Phase 2: news sentiment 2022-06-08 to 2023-12-18, 385 trading days.**
- Headlines from the FNSPID dataset, scored with FinBERT (CPU).
- Each headline weighted by relevance to Apple, event keywords (earnings, lawsuit, ...) and sentiment strength.
- Timing: 99.6% of articles carry a date but no time, so each counts for the next trading day. This avoids using news that was not yet public.
- Compared price-only vs. price + news on the same days, with 5-slice walk-forward validation and balanced accuracy (always-up = 0.500).

## Result (walk-forward balanced accuracy)
| Features | Model | Balanced class weights | Balanced accuracy |
|---|---|---|---|
| naive | always_majority | no | 0.500 |
| price_only | LogReg | no | 0.510 |
| price_only | LogReg | yes | 0.517 |
| price_only | RandomForest | no | 0.506 |
| price_only | RandomForest | yes | 0.516 |
| price_plus_sentiment | LogReg | no | 0.515 |
| price_plus_sentiment | LogReg | yes | 0.516 |
| price_plus_sentiment | RandomForest | no | 0.544 |
| price_plus_sentiment | RandomForest | yes | 0.508 |

Luck margin on the tested days: about +/-about 0.056.

## Limitations
- Only ~19 months of usable Apple news in the file used. The test cannot separate a small real effect from noise.
- FinBERT reads tone, not surprise: "Earnings Beat Estimates, Revenues Decline" scores strongly negative.
- Relevance and keyword weights are hand-made.
- Many headlines tagged to AAPL are not about Apple (market roundups, ticker lists).

## Next step
A coverage probe over 28M+ articles in a multi-source financial news corpus found about 17 years (2007-2023) of Apple coverage from one consistent source (`fnspid_news`). Extending the test to that period is planned.

## Run it
Google Colab, free CPU runtime. Open the notebook and run the cells in order; every code cell is followed by a verify cell.
The news data is not included (research dataset; see the FNSPID terms). Prices come from yfinance.

*Not financial advice. Backtested results do not predict real performance.*
