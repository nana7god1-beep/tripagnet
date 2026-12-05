from contextlib import contextmanager
from fcntl import LOCK_EX, flock
from pathlib import Path

from pydantic import BaseModel, Field

from context import Conversation
from models import Plan
from observability import TurnTrace


class VersionConflict(RuntimeError):
    """The plan or conversation changed after this turn started."""


class PublishedSession(BaseModel):
    plan_version: int = 0
    conversation: Conversation = Field(default_factory=Conversation)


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

    def _published(self, directory: Path) -> PublishedSession:
        head = directory / "state.json"
        if head.exists():
            return PublishedSession.model_validate_json(head.read_text(encoding="utf-8"))
        # Previously saved demo sessions migrate on their next successful write.
        legacy_versions = [int(path.stem) for path in directory.glob("*.json") if path.stem.isdigit()]
        legacy_chat = directory / "conversation.json"
        conversation = (Conversation.model_validate_json(legacy_chat.read_text(encoding="utf-8"))
                        if legacy_chat.exists() else Conversation())
        return PublishedSession(plan_version=max(legacy_versions, default=0), conversation=conversation)

    def _publish(self, directory, conversation, previous_version, plan):
        version = previous_version
        if plan is not None:
            if plan.version != previous_version + 1:
                raise VersionConflict("此方案需要基于当前版本重新生成")
            version = plan.version
            plans = directory / "plans"
            plans.mkdir(exist_ok=True)
            # Prepared versions are invisible until the state pointer is replaced.
            self._write(plans / f"{version:06}.json", plan)
        self._write(directory / "state.json", PublishedSession(plan_version=version, conversation=conversation))

    def save(self, session_id: str, plan: Plan):
        with self._locked(session_id) as directory:
            current = self._published(directory)
            self._publish(directory, current.conversation, current.plan_version, plan)

    def conversation(self, session_id: str) -> Conversation:
        return self._published(self.root / session_id).conversation

    def commit_turn(self, session_id: str, base_revision: int, base_version: int,
                    state: Conversation, plan: Plan | None = None) -> Conversation:
        with self._locked(session_id) as directory:
            current = self._published(directory)
            if current.plan_version != base_version:
                raise VersionConflict("另一个页面已更新行程，请基于最新版本重试")
            if current.conversation.revision != base_revision or state.revision != base_revision:
                raise VersionConflict("另一个页面已更新对话，请基于最新上下文重试")
            updated = state.committed()
            self._publish(directory, updated, current.plan_version, plan)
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
        latest = self._published(self.root / session_id).plan_version
        return list(range(1, latest + 1))

    @staticmethod
    def _read_plan(directory: Path, version: int) -> Plan:
        filename = f"{version:06}.json"
        current = directory / "plans" / filename
        path = current if current.exists() else directory / filename
        return Plan.model_validate_json(path.read_text(encoding="utf-8"))

    def get(self, session_id: str, version: int) -> Plan:
        directory = self.root / session_id
        if version < 1 or version > self._published(directory).plan_version:
            raise FileNotFoundError(f"行程版本 {version} 尚未发布")
        return self._read_plan(directory, version)

    def snapshot(self, session_id: str) -> tuple[Plan | None, Conversation]:
        directory = self.root / session_id
        current = self._published(directory)
        plan = self._read_plan(directory, current.plan_version) if current.plan_version else None
        return plan, current.conversation

    def latest(self, session_id: str) -> Plan | None:
        return self.snapshot(session_id)[0]
