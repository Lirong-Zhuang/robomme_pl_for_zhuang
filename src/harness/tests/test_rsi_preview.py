"""V3 may inspect existing evaluations without editing or resuming them."""

import json

import pytest

from harness.rsi.controller import preview_review
from harness.runtime.runner import episode_requests
from harness.runtime.runner import resume_episodes


@pytest.fixture
def run_dir(tmp_path):
    configs = tmp_path / "task_configs"
    configs.mkdir()
    (configs / "PickHighlight.json").write_text('{"schema_version":"task_config.v2"}', encoding="utf-8")
    records = [
        {"task": "PickHighlight", "repeat_id": 1, "episode_id": 0, "status": "success"},
        {"task": "BinFill", "repeat_id": 1, "episode_id": 0, "status": "success"},
        {"task": "PickHighlight", "repeat_id": 2, "episode_id": 0, "status": "fail", "raw": "<image>"},
        {"task": "PickHighlight", "repeat_id": 2, "episode_id": 1, "status": "error"},
    ]
    (tmp_path / "episodes.jsonl").write_text("\n\n".join(map(json.dumps, records)), encoding="utf-8")
    return tmp_path


def test_preview_is_read_only_and_scoped_to_one_task(run_dir):
    def snapshot():
        return {p: p.read_bytes() for p in run_dir.rglob("*") if p.is_file()}

    before = snapshot()
    system, user = preview_review(run_dir, "PickHighlight", episode_id=0, repeat_id=2)
    assert snapshot() == before
    assert system["role"] == "system"
    assert "<image>" not in user["content"]
    context = json.loads(user["content"])
    assert context["trace"]["raw"] == "<image>"
    assert context["summary"]["successes"] == 1
    assert context["summary"]["episodes"] == 3
    assert context["task_config"] == {"schema_version": "task_config.v2"}
    assert "trace" not in json.loads(preview_review(run_dir, "PickHighlight")[1]["content"])


def test_preview_rejects_missing_or_ambiguous_evidence(run_dir):
    with pytest.raises(ValueError, match="No episode"):
        preview_review(run_dir, "PickHighlight", episode_id=99)
    with pytest.raises(ValueError, match="Invalid task"):
        preview_review(run_dir, "../PickHighlight")
    path = run_dir / "episodes.jsonl"
    path.write_bytes(path.read_bytes() + b"\n" + path.read_bytes())
    with pytest.raises(ValueError, match="Duplicate episode"):
        preview_review(run_dir, "PickHighlight")


def test_runner_preserves_v2_order_and_retries_only_errors(run_dir):
    path = run_dir / "episodes.jsonl"
    records, completed = resume_episodes(path, overwrite=False)
    assert len(records) == 4
    assert resume_episodes(path, overwrite=True) == ([], set())
    requested = episode_requests(["PickHighlight"], [1, 0], 2)
    assert [key for key in requested["PickHighlight"] if key not in completed] == [
        (1, "PickHighlight", 1), (2, "PickHighlight", 1),
    ]
