from contextlib import contextmanager
from fcntl import flock, LOCK_EX
from pathlib import Path

from context import Conversation
from models import Plan
from observability import TurnTrace


class VersionConflict(RuntimeError):
    """The plan or conversation changed after this turn started."""


class PlanStore:
    def __init__(self, root: Path):
        self.root = root

    @contextmanager
    def _locked(self, session_id):
        directory = self.root / session_id
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / ".lock").open("a") as lock_file:
            flock(lock_file, LOCK_EX)
            yield directory

    @staticmethod
    def _write(path, entity):
        temp = path.with_suffix(".tmp")
        temp.write_text(entity.model_dump_json(indent=2), encoding="utf-8")
        temp.replace(path)

    def _check_version(self, session_id, expected):
        versions = self.versions(session_id)
        if (versions[-1] if versions else 0) != expected:
            raise VersionConflict("另一个页面已更新行程，请基于最新版本重试")

    def save(self, session_id: str, plan: Plan):
        with self._locked(session_id) as directory:
            self._check_version(session_id, plan.version - 1)
            self._write(directory / f"{plan.version:06}.json", plan)

    def conversation(self, session_id: str) -> Conversation:
        file = self.root / session_id / "conversation.json"
        return Conversation.model_validate_json(file.read_text(encoding="utf-8")) if file.exists() else Conversation()

    def commit_turn(self, session_id: str, base_revision: int, base_version: int,
                    state: Conversation, plan: Plan | None = None) -> Conversation:
        with self._locked(session_id) as directory:
            self._check_version(session_id, base_version)
            if self.conversation(session_id).revision != base_revision:
                raise VersionConflict("另一个页面已更新对话，请基于最新上下文重试")
            if plan is not None:
                if plan.version != base_version + 1:
                    raise VersionConflict("此方案需要基于当前版本重新生成")
                self._write(directory / f"{plan.version:06}.json", plan)
            updated = state.committed()
            self._write(directory / "conversation.json", updated)
            return updated

    def save_trace(self, session_id: str, report: TurnTrace):
        directory = self.root / session_id / "traces"
        directory.mkdir(parents=True, exist_ok=True)
        self._write(directory / f"{report.id}.json", report)

    def latest_trace(self, session_id: str) -> TurnTrace | None:
        directory = self.root / session_id / "traces"
        path = max(directory.glob("*.json"), key=lambda entry: entry.stat().st_mtime_ns, default=None)
        return TurnTrace.model_validate_json(path.read_text(encoding="utf-8")) if path else None

    def versions(self, session_id: str) -> list[int]:
        return sorted(int(path.stem) for path in (self.root / session_id).glob("*.json") if path.stem.isdigit())

    def get(self, session_id: str, version: int) -> Plan:
        path = self.root / session_id / f"{version:06}.json"
        return Plan.model_validate_json(path.read_text(encoding="utf-8"))

    def latest(self, session_id: str) -> Plan | None:
        versions = self.versions(session_id)
        return self.get(session_id, versions[-1]) if versions else None
