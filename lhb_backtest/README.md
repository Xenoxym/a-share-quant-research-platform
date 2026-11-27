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

## First commands

| Command | What to expect |
| --- | --- |
| `python -X utf8 tools/start.py ashare template` | Print the A-share strategy, execution costs and date settings as JSON. |
| `python -X utf8 tools/start.py crypto` | Print an example design for the crypto simulator. |
| `python -X utf8 tools/start.py etf` | Show the options for fetching the six-ETF panel. |
| `python -X utf8 tools/start.py execution` | List the commands for registered research plans. |
| `python -X utf8 tools/start.py ashare` | Open the local A-share strategy workbench. |

After setup, Windows users can also double-click `开始研究.cmd` in the repository root to open the A-share event workbench.

For an offline check with a concrete market convention, run the intraday comparison tests. The synthetic session splits the morning and afternoon at the Shanghai lunch break. Hourly bars end at 10:30, 11:30, 14:00 and 15:00 local time.

```sh
python -m pytest -q tests/test_intraday_comparison.py
```

For the full software suite, run `python -m pytest -q`. Tests use local temporary storage. Historical simulations require configured inputs. The ETF acquisition tool also requires the optional `etf` dependency group and network access.

Some synthetic tests start a numerical worker. On Windows the public runner checks available commit capacity as well as physical memory. If it reports `Insufficient Windows commit headroom`, the job stays `planned`. The error gives the observed capacity and the amount required to start that job. [Worker resource checks](src/researchops/resources.py)

## Run with your own inputs

1. Set data locations in the configuration templates and make sure the input contains the instruments, trading calendar and dates your study needs. [Configuration](config) · [Data contract](docs/DATA_CONTRACT.md)
2. Record when each input became knowable. Keep training dates separate from evaluation dates and specify when a signal can first trade. [Model research guide](docs/ML_RESEARCH_GUIDE.md)
3. Define the account rules, comparator, costs and budget. For a registered experiment, preserve the resulting run ID so the same plan can be inspected or resumed. [Execution guide](docs/EXECUTION_GUIDE.md)

For the public source layout, private dependencies and the scope of older reports, see the [source guide](docs/SOURCE_GUIDE.md).

[Project map](docs/PROJECT_MAP.html) · [ML blueprint](docs/ML_SYSTEM_BLUEPRINT_20261005.html) · [Delivery plan](docs/CODEX_PROJECT_DELIVERY_PLAN_20261005.html) · [Build history](docs/BUILD_PROGRESS_20261006.md)
