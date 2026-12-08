"""Run a portfolio verification bundle and retain logs for each check."""

import json
import os
import subprocess
import sys
from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path

from agent import model_provider

ROOT = Path(__file__).resolve().parents[1]


def run_bundle(output, *, live=False, quick=False):
    output.mkdir(parents=True, exist_ok=False)
    results = []

    def check(name, args, skip=None):
        if skip:
            results.append({"check": name, "status": "skipped", "reason": skip})
            return
        logfile = output / f"{name}.log"
        with logfile.open("w", encoding="utf-8") as log:
            child = subprocess.run([sys.executable, "-m", *args], cwd=ROOT, stdout=log,
                                   stderr=subprocess.STDOUT, check=False)
        results.append({"check": name, "status": "passed" if child.returncode == 0 else "failed",
                        "exit_code": child.returncode, "log": logfile.name})

    check("tests", ["pytest", "-q"])
    check("planner", ["eval.run", "--output", str(output / "planner.json")])
    check("load", ["eval.load"])
    check("multi-city-load", ["eval.multi_city", "--output", str(output / "multi-city-load.json")])
    check("journey-load", ["eval.journey_load", "--output", str(output / "journey-load.json")])
    check("pilot-dry-run", ["eval.pilot", "dry-run", "--output", str(output / "pilot-dry-run")])

    def dialogues(mode, flag, skip, selector):
        paths = [output / f"dialogue-{mode}-{context}.json" for context in ("recent", "draft-only")]
        for context, path in zip(("recent", "draft-only"), paths):
            check(path.stem, ["eval.dialogue", *flag, *selector, "--context", context,
                              "--output", str(path)], skip=skip)
        check(f"compare-{mode}", ["eval.compare", *map(str, paths), "--output", str(output / f"compare-{mode}.md")],
              skip=skip or ("配对报告未完整生成" if not all(path.exists() for path in paths) else None))

    dialogues("replay", [], None, [])
    check("holdout-replay-compact", ["eval.dialogue", "--suite", "holdout", "--execution", "compact",
                                    "--repeats", "3", "--output", str(output / "holdout.json")])
    check("requirements-replay-compact", ["eval.dialogue", "--suite", "requirements", "--execution", "compact",
                                         "--output", str(output / "requirements.json")])
    if live:
        selector = ["--case", "D01", "--case", "D03"] if quick else []
        dialogues("live", ["--live", "--execution", "compact"], None if model_provider() else "未配置模型密钥", selector)
        check("amap", ["eval.online", "--output", str(output / "amap.json")],
              None if os.getenv("AMAP_KEY") else "未配置高德密钥")

    (output / "summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return results


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Call the configured external services")
    parser.add_argument("--quick", action="store_true", help="Run two live dialogue cases per context setting")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.quick and not args.live:
        parser.error("--quick 需与 --live 一起使用")
    suffix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = (args.output or ROOT / ".runtime" / f"release-{suffix}").resolve()
    try:
        results = run_bundle(output, live=args.live, quick=args.quick)
    except FileExistsError:
        parser.error("请指定一个新的报告目录")
    for row in results:
        print(f"{row['status']:7} {row['check']}" + (f" · {row['reason']}" if "reason" in row else ""))
    print(f"验证报告 {output}")
    return int(any(row["status"] != "passed" for row in results))


if __name__ == "__main__":
    raise SystemExit(main())
