# Installation and command guide

**English** · [简体中文](README.zh-CN.md) · [Repository overview](../README.md)

Run the command-line tools from this directory. The Python distribution is named `a-share-quant-research-platform`. Historical scripts use the `src.*` and `compat.*` import paths.

## Install from a source checkout

Use Python 3.12 for the examples below. Start in the repository root. On Windows PowerShell, call the virtual environment's interpreter directly.

```powershell
py -3.12 -m venv .venv
cd lhb_backtest
..\.venv\Scripts\python.exe -m pip install -e ".[research,dev]"
..\.venv\Scripts\python.exe -X utf8 tools/start.py --list
```

On Linux or macOS, use a POSIX shell.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
cd lhb_backtest
python -m pip install -e ".[research,dev]"
python -X utf8 tools/start.py --list
```

The commands below use `python` from the activated environment. On Windows, you can keep using `..\.venv\Scripts\python.exe` in its place. The tools, templates and guides are part of the source checkout. [Package metadata and dependencies](pyproject.toml)

## Explore without market data

The following commands work after installation in a fresh checkout. Templates print JSON and help commands show the available arguments. To open a browser workbench instead, run `python tools/start.py home` for disclosures or `python tools/start.py ashare` for technical strategies. On Windows, `开始研究.cmd` in the repository root opens the disclosure workbench.

| What would you like to inspect? | Command | What to look for |
| --- | --- | --- |
| An institutional net-buying event | `python -X utf8 tools/start.py home template` | The strategy card specifies a 5-session holding period, 10 position slots, transaction costs and a matching tolerance for control events. |
| A recurring stock selection rule | `python -X utf8 tools/start.py ashare template` | The example ranks up to 20 stocks monthly using a 252-session lookback and a 21-session skip. Costs and participation limits are in a separate execution block. |
| A model benchmark before fitting | `python -X utf8 tools/ml_research.py plan` | Read the hypothesis, controls, chronological splits and 5-session relative-return target. The default snapshot ID refers to a historical development workspace. |
| A crypto order simulation | `python -X utf8 tools/start.py crypto` | The sample BTC/USDT breakout specifies when bars become available, how long an order can wait, and how fees and slippage are charged. |
| ETF or research-plan options | `python -X utf8 tools/start.py etf` or `python -X utf8 tools/start.py execution` | The first prints the collector's output-directory argument. The second lists operations for registering, inspecting, resuming and verifying local research. |

For runnable examples of three market rules, use the synthetic tests.

```sh
python -m pytest -q tests/test_intraday_comparison.py tests/test_alpha_dsl.py tests/test_crypto_event_engine.py
```

The A-share bars aggregate separately on either side of the lunch break, giving hourly closes at 10:30, 11:30, 14:00 and 15:00 Shanghai time. The factor-expression tests reject a look into the future and incompatible units. The crypto replay checks that an order based on a closed bar waits for an eligible fill and that the resulting ledger reconciles.

## Work with your own A-share data

Start with data you are authorized to use. Set paths in `config/config.yaml` and check instrument identifiers, trading dates, adjustment conventions, publication times and volumes. The two workbenches use different inputs and address different questions. [Configuration](config) · [Data contract](docs/DATA_CONTRACT.md)

**Dragon and Tiger List disclosures (龙虎榜).** The event workbench joins cleaned disclosure summaries and broker-seat detail to quotes, a trading calendar and security metadata. The default event study compares institutional net-buying events with matched controls. A disclosure made after the close first becomes actionable at a later trading opportunity. For an existing labeled event table, the sample scripts show how to query it with DuckDB, compare factor quantiles and group results. [Event card](config/institutional_research.json) · [SQL event queries](samples/sample_08_event_query.py) · [Factor quantiles](samples/sample_06_factor_quantiles.py) · [Group analysis](samples/sample_07_group_analysis.py)

**Price and volume strategies.** The technical workbench builds its universe using historical Shanghai and Shenzhen main-board listings and daily security status. Its account simulator applies T+1 selling, 100-share purchase lots, price-limit checks and participation caps. Inspect the quantities requested and filled, along with rejection reasons, when a target weight fails to become a holding. The configured-fee and zero-cost scenarios each maintain their own cash and positions. [Strategy settings](config/technical_research.json) · [Account rules](src/technical/portfolio.py)

For a completed run, replace `EVENT_RUN_DIR` or `TECHNICAL_RUN_DIR` with its actual directory. Keep its frozen input snapshot available.

```sh
python tools/start.py home verify EVENT_RUN_DIR
python tools/start.py ashare verify TECHNICAL_RUN_DIR
python tools/verify_technical.py TECHNICAL_RUN_DIR
```

The first two verify manifests and frozen files. The last command reconstructs daily cash and share balances from the ledger, then checks fills and fees against the input quotes. For an event account, use `python tools/verify_workbench.py EVENT_RUN_DIR`. [Technical account audit](tools/verify_technical.py) · [Event account audit](tools/verify_workbench.py)

## Take features and models through a registered experiment

A factor expression has input units, a source version and a lookback requirement. Decide when each observation was usable, fit on training dates, and wait for the return label to mature before evaluating a forecast. The five-day shape module includes a training-only price/volume dictionary. The example ML benchmark compares ridge regression and a constrained boosted tree against fixed rankings. For a real plan, use your own snapshot ID with `tools/ml_research.py plan --snapshot SNAPSHOT_ID`. [Factor expressions](src/alpharesearch/dsl.py) · [Five-day shapes](src/alpharesearch/multiday_shapes.py) · [Model research guide](docs/ML_RESEARCH_GUIDE.md)

For registered work, start with an existing task, its session file, a bounded plan and local inputs. Replace the uppercase arguments below with your own IDs or files.

```sh
python tools/execution.py brief TASK_ID
python tools/execution.py status PLAN_ID
python tools/execution.py run --file PLAN.json --session SESSION.json --steps 1
```

`brief` reads the task record and `status` reads saved plan progress. The last command can start work. Reuse the same plan to continue from its recorded steps. The execution tool also exposes commands for turning saved model scores into an account proposal, reading training diagnostics and verifying a copied evidence bundle offline. [Execution guide](docs/EXECUTION_GUIDE.md) · [Task and session guide](docs/WORKER_GUIDE.md)

## Replay crypto events or build an ETF panel

With your own time-stamped crypto bars and validated design, `replay(bars, design, account_id)` returns simulated orders, fills, funding and an equity history. Each bar carries market time and availability time. The synthetic tests show how to construct the inputs, restart a saved stream and audit its cash flows. [Replay API](src/cryptoresearch/engine.py) · [Runnable examples](tests/test_crypto_event_engine.py)

To fetch ETF data, install the optional calendar dependency and supply a directory under this application. This example accesses Yahoo's chart endpoint and writes files. The collector requests daily history for SPY, EFA, IEF, VNQ, DBC and BIL within its fixed 2006–2025 window. Its output includes the instrument panel, trading calendar and a receipt with file hashes. [ETF collector](tools/markets/global_assets/fetch_public_etfs.py)

```sh
python -m pip install -e ".[etf]"
python tools/start.py etf --output data/etf_daily
```

## Full software check

Run `python -m pytest -q` to exercise the public software suite with temporary local storage. Some tests start a numerical worker. On Windows it checks available commit capacity and physical memory. An `Insufficient Windows commit headroom` message gives the observed capacity and the amount needed to start the job, which stays `planned`. Historical strategy results require the original inputs and execution records. [Worker resource checks](src/researchops/resources.py) · [Public source guide](docs/SOURCE_GUIDE.md)

[Project map](docs/PROJECT_MAP.html) · [ML blueprint](docs/ML_SYSTEM_BLUEPRINT_20261005.html) · [Delivery plan](docs/CODEX_PROJECT_DELIVERY_PLAN_20261005.html) · [Build history](docs/BUILD_PROGRESS_20261006.md)
