# Multi-Market Quant Research Platform

**English** · [简体中文](README.zh-CN.md)

A local Python research platform for Chinese A-shares, with a crypto event simulator and daily ETF data tools. It started with China's *Dragon and Tiger List* (龙虎榜), an exchange disclosure of unusual trading activity. By the time the next session opens, can a trader still act on the signal at an attainable price? The same workspace now lets you test price and financial signals, fit models, simulate portfolios and trace a result back to its inputs.

## Start with two strategies

With Python 3.12 and a virtual environment activated, run these commands from the repository root. Both templates print JSON and work without market data.

```sh
cd lhb_backtest
python -m pip install -e ".[research,dev]"
python -X utf8 tools/start.py --list
python -X utf8 tools/start.py home template
python -X utf8 tools/start.py ashare template
```

The first template studies **institutional net buying disclosed on the Dragon and Tiger List**. Its default holding period is five sessions with up to ten positions. The second ranks stocks monthly on price momentum with a 252-session lookback, skipping the most recent 21 sessions and targeting up to 20 holdings. Inspect the eligibility rules, position sizes and costs before supplying any data. [Installation and command guide](lhb_backtest/README.md)

## A-share event research

- **Reconstruct a disclosure.** The event pipeline joins trading summaries, disclosed broker seats and daily quotes. It calculates buy-side and sell-side concentration separately and keeps single-day and multi-day disclosures distinct. This lets you ask whether buying was concentrated in one reported seat without double-counting overlapping reports. [Disclosure features](lhb_backtest/docs/ALPHA_LHB_FEATURES.md)
- **Choose a comparison.** The event workbench can match a signal stock to another eligible event on the same day using float market value, recent momentum and trading amount. The numbered examples also cover custom filters, factor quantiles, grouped statistics and a threshold grid ranked on the training period. [Matching implementation](lhb_backtest/src/workbench/research.py) · [Ten worked examples](lhb_backtest/samples)
- **Inspect the result.** Follow individual events or generate an HTML report with return distributions. Event-level statistics describe the selected observations. To study overlapping trades competing for the same cash, use the portfolio account. [Event query](lhb_backtest/samples/sample_08_event_query.py) · [Charts and report](lhb_backtest/samples/sample_09_plots_report.py)

## From market data to a model score

| Research task | What the public source implements | Entry points |
| --- | --- | --- |
| Build and check a price history | Decode TDX daily files, normalize intraday bars, aggregate across morning and afternoon sessions separately, and reconcile them with daily OHLC, volume and turnover. Compare a vendor snapshot with a retained baseline when a delivery changes. | [Intraday comparisons](lhb_backtest/src/data_sources/intraday_comparison.py) · [Snapshot comparison](lhb_backtest/tools/compare_vendor_snapshots.py) |
| Establish what was knowable | Keep a financial report's period end separate from its announcement date. Track input availability, decision time and the date a forward label matures. A later correction to a statement needs its own evidence before using the value historically. | [Disclosure index](lhb_backtest/src/ingestion/financial_publications.py) · [Label timing](lhb_backtest/src/alpharesearch/horizon_clocks.py) |
| Define and screen a factor | Register features with units, write expressions using ranks, lags and rolling windows, and inspect missing values and redundancy. A library of 64 predefined expressions supplies hypotheses across eight groups. | [Expression operators](lhb_backtest/docs/ALPHA_NUMERICAL_OPERATORS.md) · [Expression library](lhb_backtest/src/alpharesearch/meaningful_library.py) · [Screening guide](lhb_backtest/docs/ALPHA_SCREENING.md) |
| Represent a multi-day pattern | Build price and volume paths from five trading sessions, fit eight representative shapes on the supplied training rows and encode their order. Separate utilities assemble lagged sequences and their missing-data masks. | [Five-day shapes](lhb_backtest/src/alpharesearch/multiday_shapes.py) · [Sequence inputs](lhb_backtest/src/alpharesearch/sequence.py) |
| Compare models | Use the common adapter for Ridge, Elastic Net, Huber regression, random forests, extremely randomized trees, histogram gradient boosting and a multilayer perceptron. The training protocol records date splits, preprocessing and the chosen target. | [Model implementations](lhb_backtest/src/alpharesearch/models.py) · [Training protocol](lhb_backtest/src/alpharesearch/learning.py) |
| Interpret a score | Inspect prediction coverage, returns by score quantile and daily RankIC, the rank correlation between scores and later returns. Positive RankIC means higher-scored stocks tended to rank higher on realized returns that day. Account simulation answers how much of that opportunity could be captured after costs. | [Evaluation code](lhb_backtest/src/mlresearch/evaluation.py) · [Scores to holdings](lhb_backtest/docs/ALPHA_SCORE_TO_ACCOUNT.md) |

## What happens when a signal reaches the account?

Suppose a stock enters the target portfolio on Friday. At the next session's open, the A-share simulator checks cash, lot size, price limits and trading capacity. A suspension can leave the buy unfilled, while T+1 prevents shares bought that day from being sold the same day. The order record preserves requested shares, filled shares and the reason for a shortfall. The technical account models Shanghai and Shenzhen main-board trading rules. [Portfolio simulator](lhb_backtest/src/technical/portfolio.py)

Run diagnostics on the configured-cost account, a zero-slippage account or a zero-transaction-cost account. Each follows its own cash and positions. Inspect the day and stock behind a missed fill or a drawdown, then independently reconstruct cash, shares, daily equity and fees from the saved records. [Trade and drawdown diagnostics](lhb_backtest/src/technical/diagnostics.py) · [Account audit](lhb_backtest/docs/ALPHA_ACCOUNT_AUDIT.md)

To see one of those rules in action, run this synthetic example from `lhb_backtest/`. A stock opens at its lower price limit. The test checks that the sell order fills zero shares, the position stays on the books, and the sale goes through the following session.

```sh
python -m pytest -q tests/test_technical.py::test_unfilled_exit_is_retried_and_does_not_disappear
```

## Crypto and ETF tools

| Market | What you can do |
| --- | --- |
| Crypto | Replay bars under explicit assumptions about arrival time, order expiry, fees, slippage and funding. Compare rebound, breakout and breakdown rules with cash or buy-and-hold. The paper ledger records simulation events and versioned recommendations. Execution is simulated. [Engine](lhb_backtest/src/cryptoresearch/engine.py) · [Paper accounts](lhb_backtest/src/cryptoresearch/paper.py) · [Ledger](lhb_backtest/src/cryptoresearch/ledger.py) |
| US-listed ETFs | Build a common daily panel for SPY, EFA, IEF, VNQ, DBC and BIL. The collector checks symbols, currency, session dates and the meaning of adjusted prices, and records which responses produced the panel. Use the launcher's `etf` route to inspect the options before requesting data. [ETF collector](lhb_backtest/tools/markets/global_assets/fetch_public_etfs.py) |

## Running and revisiting a study

For a registered experiment, save the hypothesis, comparator, input snapshot, dates and budget before running it. The execution tools can resume the same plan, inspect saved training diagnostics, build an account from existing scores, compare compatible account runs and verify a backup offline. A prediction seal binds a saved forecast to a content hash. Proof of publication time requires a separate timestamp. [Execution guide](lhb_backtest/docs/EXECUTION_GUIDE.md) · [Execution CLI](lhb_backtest/tools/execution.py)

The source checkout includes configuration templates, synthetic tests, examples and selected guides. Supply market data you have permission to use for historical runs. The full research workspace also has data-update tracking and a market-by-market catalog of studies and reports. Raw quotes, trained models, order records and the original experiment database remain there. Most detailed research notes are in Chinese and carry the date of the work they describe. The owner has yet to choose a public software license. [Data contract](lhb_backtest/docs/DATA_CONTRACT.md) · [Public source guide](lhb_backtest/docs/SOURCE_GUIDE.md)

[Project map](lhb_backtest/docs/PROJECT_MAP.html) · [ML blueprint](lhb_backtest/docs/ML_SYSTEM_BLUEPRINT_20261005.html) · [Delivery plan](lhb_backtest/docs/CODEX_PROJECT_DELIVERY_PLAN_20261005.html) · [Build history](lhb_backtest/docs/BUILD_PROGRESS_20261006.md)
