"""Prepare masked itinerary reviews and summarize a paired field trial."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import median
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Arm = Literal["manual", "agent"]
Choice = Literal["A", "B"]
Outcome = Literal["usable", "pending", "infeasible", "failed"]
ARMS = ("manual", "agent")


class Entry(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Case(Entry):
    id: Text
    task: Text
    hard_constraints: list[Text] = Field(min_length=1)
    evidence: list[Text] = Field(min_length=1)


class Run(Entry):
    case_id: Text
    arm: Arm
    operator: Text
    answer: Text
    elapsed_seconds: Annotated[float, Field(gt=0, allow_inf_nan=False)] | None = None
    lookups: list[Text] = Field(default_factory=list)
    trip_record: Text | None = None


class PilotInput(Entry):
    mode: Literal["field", "dry_run"]
    cases: list[Case] = Field(min_length=1)
    runs: list[Run] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_pairs(self):
        case_ids = {case.id for case in self.cases}
        if len(case_ids) != len(self.cases):
            raise ValueError("任务编号重复")
        processed = set()
        assignments = set()
        for run in self.runs:
            if run.case_id not in case_ids:
                raise ValueError(f"未登记任务 {run.case_id}")
            if (run.case_id, run.arm) in processed:
                raise ValueError(f"任务 {run.case_id} 的 {run.arm} 处理记录重复")
            if (run.case_id, run.operator) in assignments:
                raise ValueError(f"任务 {run.case_id} 的两组须使用不同处理者")
            if self.mode == "field" and run.elapsed_seconds is None:
                raise ValueError(f"正式试用须记录任务 {run.case_id} 的实测处理耗时")
            if self.mode == "dry_run" and run.elapsed_seconds is not None:
                raise ValueError("离线演练的人工处理耗时应为空")
            processed.add((run.case_id, run.arm))
            assignments.add((run.case_id, run.operator))
        return self


class Review(Entry):
    case_id: Text
    choice: Choice
    outcome: Outcome
    critical_errors: list[Text] = Field(default_factory=list)
    note: Text | None = None

    @model_validator(mode="after")
    def check_outcome(self):
        if self.critical_errors and self.outcome in {"usable", "infeasible"}:
            raise ValueError("存在关键错误时不能标为可采用或确实无解")
        return self


class Reviews(Entry):
    packet_id: Text
    reviewer: Text
    rows: list[Review]


def blind_packet(pilot: PilotInput):
    encoded = json.dumps(pilot.model_dump(mode="json"), ensure_ascii=False, sort_keys=True)
    packet_id = sha256(encoded.encode()).hexdigest()
    runs = {(run.case_id, run.arm): run for run in pilot.runs}
    cases = sorted(pilot.cases, key=lambda case: case.id)
    pairs = [case for case in cases if all((case.id, arm) in runs for arm in ARMS)]
    # Assign A and B in balanced order while keeping the key out of the review packet.
    Random(packet_id).shuffle(pairs)
    answers = {}
    for index, case in enumerate(pairs):
        arm_order = ARMS if index % 2 == 0 else ARMS[::-1]
        for choice, arm in zip(("A", "B"), arm_order):
            answers[case.id, choice] = arm
    packet = {"packet_id": packet_id, "mode": pilot.mode, "pairs": [
        {**case.model_dump(), "answers": {choice: runs[case.id, answers[case.id, choice]].answer
                                          for choice in ("A", "B")}}
        for case in sorted(pairs, key=lambda case: case.id)
    ]}
    return packet, answers


def summarize(pilot: PilotInput, reviews: Reviews):
    packet, key = blind_packet(pilot)
    if reviews.packet_id != packet["packet_id"]:
        raise ValueError("盲审包与当前输入不一致，请核对冻结的输入与盲审结果")
    runs = {(run.case_id, run.arm): run for run in pilot.runs}
    judged = {}
    for row in reviews.rows:
        slot = (row.case_id, row.choice)
        if slot not in key or slot in judged:
            raise ValueError(f"盲审结果包含未知或重复的条目 {row.case_id}/{row.choice}")
        if any(runs[row.case_id, arm].operator == reviews.reviewer for arm in ARMS):
            raise ValueError(f"任务 {row.case_id} 的复核者须独立于两组处理者")
        judged[slot] = row

    cases = {}
    incomplete = {}
    for case in pilot.cases:
        slots = [(case.id, "A"), (case.id, "B")]
        if slots[0] not in key:
            incomplete[case.id] = "missing_run"
        elif not all(slot in judged for slot in slots):
            incomplete[case.id] = "missing_review"
        else:
            cases[case.id] = {key[slot]: judged[slot] for slot in slots}

    arms = {}
    for arm in ARMS:
        results = [case[arm] for case in cases.values()]
        outcomes = Counter(row.outcome for row in results)
        arms[arm] = {
            "outcomes": dict(outcomes),
            "usable_rate": outcomes["usable"] / len(results) if results else None,
            "tasks_with_critical_errors": sum(bool(row.critical_errors) for row in results),
            "manual_lookups": sum(len(runs[case_id, arm].lookups) for case_id in cases),
        }
    timing = None
    if pilot.mode == "field":
        comparable = [case_id for case_id, case in cases.items() if all(row.outcome == "usable" for row in case.values())]
        savings = [runs[case_id, "manual"].elapsed_seconds - runs[case_id, "agent"].elapsed_seconds
                   for case_id in comparable]
        timing = {"both_usable_pairs": len(comparable), "median_seconds_saved": median(savings) if savings else None}
    return {"mode": pilot.mode, "packet_id": packet["packet_id"], "registered_cases": len(pilot.cases),
            "paired_reviewed": len(cases), "incomplete": incomplete, "arms": arms, "timing": timing,
            "case_results": {case_id: {arm: {"outcome": row.outcome, "critical_errors": row.critical_errors,
                                              "note": row.note, "lookups": runs[case_id, arm].lookups,
                                              "trip_record": runs[case_id, arm].trip_record}
                                       for arm, row in case.items()} for case_id, case in cases.items()}}


def dry_run(output: Path):
    from eval.run import CASES, evaluate

    selected = {"R01", "R02", "R03", "R04", "H02", "H03", "I02", "F01"}
    fixture_cases = [json.loads(line) for line in CASES.read_text(encoding="utf-8").splitlines()]
    observed = {row["case"]: row for row in evaluate() if row["case"] in selected}
    if set(observed) != selected:
        raise ValueError("离线演练用例不完整")
    status = {"ready": "usable", "partial": "pending", "infeasible": "infeasible"}
    expected = {case["id"]: case for case in fixture_cases if case["id"] in selected}
    pilot = PilotInput(mode="dry_run", cases=[Case(id=case_id, task=f"杭州离线行程用例 {case_id}",
                                                    hard_constraints=["按固定的排程验收条件复核"],
                                                    evidence=[f"eval/cases.jsonl · {case_id}"])
                                               for case_id in sorted(selected)], runs=[
        Run(case_id=case_id, arm=arm, operator=f"dry-{arm}",
            answer=f"结果状态为 {expected[case_id]['expected'] if arm == 'manual' else observed[case_id]['actual']}。")
        for case_id in sorted(selected) for arm in ARMS
    ])
    packet, key = blind_packet(pilot)
    reviews = Reviews(packet_id=packet["packet_id"], reviewer="dry-fixture-check", rows=[
        Review(case_id=case_id, choice=choice,
               outcome=status[expected[case_id]["expected"]] if arm == "manual" or observed[case_id]["matched"] else "failed",
               critical_errors=["未符合固定用例验收条件"] if arm == "agent" and not observed[case_id]["matched"] else [])
        for (case_id, choice), arm in key.items()
    ])
    for name, payload in (("input.json", pilot.model_dump()), ("blind.json", packet),
                          ("reviews.json", reviews.model_dump()), ("summary.json", summarize(pilot, reviews))):
        write_json(output / name, payload)
    return all(row["matched"] for row in observed.values())


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_input(path: Path):
    from trial_record import TrialRecord

    pilot = PilotInput.model_validate_json(path.read_text(encoding="utf-8"))
    for run in pilot.runs:
        if run.trip_record is None:
            continue
        report_path = path.parent / run.trip_record
        record = TrialRecord.model_validate_json(report_path.read_text(encoding="utf-8"))
        if pilot.mode == "field" and (record.scenario != "online" or record.city != "杭州"):
            raise ValueError(f"任务 {run.case_id} 的正式试用须关联杭州在线行程记录")
    return pilot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    blind = commands.add_parser("blind")
    summary = commands.add_parser("summarize")
    demo = commands.add_parser("dry-run")
    demo.add_argument("--output", type=Path, default=Path(".runtime/pilot-dry-run"))
    for command in (blind, summary):
        command.add_argument("input", type=Path)
        command.add_argument("--output", type=Path, required=True)
    summary.add_argument("reviews", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "dry-run":
            matched = dry_run(args.output)
            print(f"离线演练 8 个杭州用例 · {'全部符合预期' if matched else '有用例未满足预期'} · {args.output}")
            return int(not matched)
        pilot = load_input(args.input)
        if args.command == "blind":
            packet, _ = blind_packet(pilot)
            write_json(args.output, packet)
            print(f"盲审包含 {len(packet['pairs'])}/{len(pilot.cases)} 个完整配对 · {args.output}")
        else:
            reviews = Reviews.model_validate_json(args.reviews.read_text(encoding="utf-8"))
            report = summarize(pilot, reviews)
            write_json(args.output, report)
            print(f"完成盲审 {report['paired_reviewed']}/{report['registered_cases']} 个配对 · {args.output}")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
