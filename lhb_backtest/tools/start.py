"""One human launcher; delegates to existing tools without creating experiments."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ROUTES = {
    "home": ("A-share event workbench / A股事件工作台", "tools/workbench.py", ["serve"]),
    "ashare": ("A-share technical workbench / A股技术工作台", "tools/markets/ashare/technical_research.py", ["serve"]),
    "crypto": ("Simulated crypto strategy template / 加密模拟策略模板", "tools/markets/crypto/strategy_template.py", []),
    "etf": ("ETF data collector help / ETF 数据工具帮助", "tools/markets/global_assets/fetch_public_etfs.py", ["--help"]),
    "execution": ("Experiment plan commands / 实验计划命令", "tools/execution.py", ["--help"]),
    "legacy": ("Legacy event menu / 原龙虎榜菜单", "tools/launcher.py", []),
}


def command(route, extra=()):
    label, name, defaults = ROUTES[route]
    target = (ROOT / name).resolve()
    if not target.is_relative_to(ROOT) or not target.is_file():
        raise FileNotFoundError(f"入口不存在：{target}")
    args = list(extra) if extra else list(defaults)
    return {"label": label, "cwd": str(ROOT),
            "argv": [sys.executable, "-X", "utf8", "-B", str(target), *args]}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Start a public workspace tool. The default opens the A-share event workbench.")
    parser.add_argument("--list", action="store_true", help="只列出入口")
    parser.add_argument("--dry-run", action="store_true", help="只显示将运行的命令")
    parser.add_argument("route", nargs="?", default="home", choices=ROUTES)
    parser.add_argument("arguments", nargs=argparse.REMAINDER,
                        help="传给原工具的参数；提供时替代该入口默认参数")
    args = parser.parse_args(argv)
    if args.list:
        print(json.dumps({k: v[0] for k, v in ROUTES.items()}, ensure_ascii=False, indent=2))
        return 0
    extra = args.arguments[1:] if args.arguments[:1] == ["--"] else args.arguments
    call = command(args.route, extra)
    if args.dry_run:
        print(json.dumps(call, ensure_ascii=False, indent=2))
        return 0
    return subprocess.run(call["argv"], cwd=call["cwd"], check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
