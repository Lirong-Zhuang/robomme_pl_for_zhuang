"""End-to-end Agentic evaluation: init plan, VLM loop, grounding, actions."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import shutil
import string
import sys
import time
import traceback
from collections import deque
from collections.abc import Mapping
from dataclasses import asdict
from dataclasses import is_dataclass
from dataclasses import replace
from datetime import datetime
from datetime import timezone
from pathlib import Path
from typing import Any

import imageio.v3 as iio
import numpy as np
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parents[2]
THIRD_PARTY_ROOT = REPO_ROOT / "third_party" / "robomme_benchmark" / "src"
ROBOMME_EXAMPLES_ROOT = REPO_ROOT / "examples" / "robomme"
for root in (REPO_ROOT / "src", THIRD_PARTY_ROOT, ROBOMME_EXAMPLES_ROOT):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from harness.acceptance import knowledge_sha256
from harness.actions import ActionExecutor
from harness.actions import build_action_registry
from harness.actions import resolve_action_arguments
from harness.eval_metrics import summarize_episode_success
from harness.grounding import F2GClient
from harness.grounding import GroundingContractRegistry
from harness.grounding import GroundingPipeline
from harness.grounding import VLM_POINT_COORDINATE_SPACES
from harness.grounding import camera_frame_from_maniskill
from harness.grounding import convert_vlm_grounding_to_pixels
from harness.grounding import depth_statistics
from harness.grounding import remap_grounding_points
from harness.grounding.contracts import pack_grasp_repair_grounding
from harness.grounding.opencv_segmenter import DEFAULT_COMPACT_DEPTH_JUMP_M
from harness.grounding.visualization import draw_grounding_overlay
from harness.grounding_prompt import coordinate_instruction
from harness.grounding_prompt import grasp_requirements
from harness.grounding_prompt import render_followup_output
from harness.grounding_prompt import render_grounding_prompt
from harness.grounding_prompt import render_subgoal_arguments
from harness.init_planning import ACTION_CATALOG_PATH
from harness.init_planning import EXAMPLE_MODES
from harness.init_planning import init_prompt_version
from harness.init_planning import run_init_planning
from harness.init_planning import validate_task_config
from harness.prompts.verification import capture_prompt
from harness.prompts.verification import verification_prompt
from harness.prompts.verification import verification_sections
from harness.task_memory import RECENT_FAILURE_LIMIT
from harness.task_memory import SubgoalResolver
from harness.task_memory import TaskMemory
from harness.task_memory import followup_verification_parameters
from harness.task_memory import sequence_closed
from harness.task_memory import uses_text_keyframes
from harness.vlm_client import AgenticVLMClient
from harness.vlm_client import VLMJSONResponseError
from mme_vla_suite.reporter_gripper_tool import DEFAULT_GRIPPER_ENDPOINT_BUFFER
from mme_vla_suite.reporter_gripper_tool import DEFAULT_GRIPPER_OPEN_POSITION
from oracle_plus.action_runtime import OraclePlusPlannerRuntime
from robomme import robomme_env
from robomme.env_record_wrapper import BenchmarkEnvBuilder
from utils import RolloutRecorder
from utils import TASK_NAME_LIST


GROUNDING_CAMERA_NAME = "grounding_camera"
AGENTIC_VERSION = "v2.0.0"
_CAPTURE_FIELDS = {"keyframe_save", "keyframe_description", "keyframe_stop_reached"}
VLM_GROUNDING_IMAGE_SHAPE = (256, 256)
ROBOMME_EPISODE_STATUSES = frozenset({"success", "fail", "timeout", "error"})


class EpisodeTimeLimitReached(TimeoutError):
    """The configured wall-clock limit for one episode was reached."""


def _remaining_episode_seconds(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise EpisodeTimeLimitReached("episode wall-clock limit reached")
    return remaining


def _open_status_path(path: str) -> Any | None:
    """Open a line-buffered status path, returning None when unavailable."""

    try:
        return open(path, "w", buffering=1, encoding="utf-8")
    except OSError:
        return None


def _status_stream() -> Any:
    """Return the launcher-provided terminal stream or normal stdout."""

    status_path = os.environ.get("AGENTIC_STATUS_PATH")
    if status_path is not None:
        stream = _open_status_path(status_path)
        if stream is not None:
            return stream
    descriptor = os.environ.get("AGENTIC_STATUS_FD")
    if descriptor is None:
        return sys.stdout
    try:
        return os.fdopen(int(descriptor), "w", buffering=1, closefd=False)
    except (OSError, ValueError):
        return sys.stdout


STATUS_STREAM = _status_stream()


def _status(message: str) -> None:
    """Write one concise status line without disrupting an active progress bar."""

    tqdm.write(message, file=STATUS_STREAM)


def _eval_eta(remaining: int, timed_episodes: int, elapsed: float) -> str:
    if remaining and not timed_episodes:
        return "ETA --:--:--"
    seconds = round(remaining * elapsed / timed_episodes) if remaining else 0
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    return f"ETA {hours:02d}:{minutes:02d}:{seconds:02d}"


def _csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _tasks(value: str) -> list[str]:
    """Expand the special ALL selector or return explicit task names."""

    tasks = _csv(value)
    if any(task.casefold() == "all" for task in tasks):
        if len(tasks) != 1:
            raise ValueError("--tasks ALL cannot be combined with explicit task names")
        return list(TASK_NAME_LIST)
    return tasks


def _episode_ids(value: str) -> list[int] | None:
    if not value.strip():
        return None
    values = [int(item) for item in _csv(value)]
    if any(item < 0 for item in values) or len(values) != len(set(values)):
        raise ValueError("episode IDs must be unique non-negative integers")
    return values


def _safe_name(value: str) -> str:
    value = value.strip()
    if not value or value in {".", ".."} or Path(value).name != value:
        raise argparse.ArgumentTypeError("run name must be one directory name")
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vlm-host", default="127.0.0.1")
    parser.add_argument("--vlm-port", type=int, required=True)
    parser.add_argument("--vlm-model", required=True)
    parser.add_argument("--vlm-model-path", required=True)
    parser.add_argument("--vlm-max-tokens", type=int, default=8192)
    parser.add_argument("--vlm-init-retry-max-tokens", type=int, default=16384)
    parser.add_argument("--vlm-model-context-limit", type=int, default=32768)
    parser.add_argument(
        "--vlm-point-coordinate-space",
        choices=sorted(VLM_POINT_COORDINATE_SPACES),
        default="pixel",
        help="coordinate convention emitted by the selected VLM",
    )
    parser.add_argument("--f2g-url", default="http://127.0.0.1:8765")
    parser.add_argument(
        "--pre-eval-gpu-snapshot",
        type=Path,
        required=True,
        help="GPU snapshot captured before the F2G and VLM services start",
    )
    parser.add_argument("--depth-scale", type=float, default=0.001)
    parser.add_argument(
        "--grounding-camera-resolution",
        type=int,
        default=768,
        help="native square resolution used by grounding_camera and F2G",
    )
    parser.add_argument(
        "--tasks",
        default="BinFill",
        help="comma-separated RoboMME task names, or ALL to run every task",
    )
    parser.add_argument("--episode-ids", default="")
    parser.add_argument("--num-episodes", type=int, default=10)
    parser.add_argument("--num-repeats", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=3000)
    parser.add_argument("--max-decisions", type=int, default=50)
    parser.add_argument("--max-episode-seconds", type=float, default=600.0)
    parser.add_argument("--history-size", type=int, default=3)
    parser.add_argument("--history-stride", type=int, default=16)
    parser.add_argument("--max-initial-observations", type=int, default=16)
    parser.add_argument(
        "--shared-init-dir", type=Path,
        help="Generate or reuse one validated Init plan per task across runs in this directory",
    )
    parser.add_argument("--k-overall", type=int, help="Overall window size including current, excluding start")
    parser.add_argument("--k-wrist", type=int, help="Wrist window size including current, excluding start")
    parser.add_argument("--init-overall", type=int, choices=(0, 1), default=1)
    parser.add_argument("--init-wrist", type=int, choices=(0, 1), default=0)
    parser.add_argument("--planner-attempts", type=int, default=3)
    parser.add_argument("--save-dir", type=Path, default=Path("runs/evaluation/agentic_v2"))
    parser.add_argument("--run-name", type=_safe_name, default=f"test_{AGENTIC_VERSION}")
    parser.add_argument(
        "--overwrite", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument(
        "--use-task-config-examples",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--task-config-example-mode",
        choices=EXAMPLE_MODES,
        default="on_demand",
        help="read examples on model request or embed the original v1 candidate set",
    )
    args = parser.parse_args()
    for limit in (args.k_overall, args.k_wrist):
        if limit is not None and limit < 0:
            parser.error("camera window sizes must be non-negative")
    return args


def _camera_options(args: argparse.Namespace) -> dict[str, int | None]:
    return {key: getattr(args, key) for key in ("k_overall", "k_wrist", "init_overall", "init_wrist")}


def _record_shared_init(directory: Path, run: str, config: dict[str, Any]) -> None:
    """Reject changes to non-camera settings when reusing one Init cache."""
    path = directory / "experiment_config.json"
    settings = {key: value for key, value in config.items() if key != "camera_options"}
    groups = {}
    hashes = {}
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        groups = previous.pop("groups")
        hashes = previous.pop("init_sha256", {})
        if previous != settings or groups.get(run, config["camera_options"]) != config["camera_options"]:
            raise RuntimeError("configuration differs from experiment_config.json; choose a fresh directory")
        for task, digest in hashes.items():
            plan = directory / f"base_{task}.json"
            if not plan.is_file() or hashlib.sha256(plan.read_bytes()).hexdigest() != digest:
                raise RuntimeError(f"shared Init plan for {task} changed or is missing; choose a fresh directory")
    groups[run] = config["camera_options"]
    _write_json(path, {**settings, "groups": groups, "init_sha256": hashes})


def _pin_shared_plan(path: Path, task: str) -> None:
    manifest = path.parent / "experiment_config.json"
    settings = json.loads(manifest.read_text(encoding="utf-8"))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    hashes = settings["init_sha256"]
    if task not in hashes:
        hashes[task] = digest
        _write_json(manifest, settings)
    elif hashes[task] != digest:
        raise ValueError(f"shared Init plan for {task} changed during evaluation")


def _make_env_with_grounding_camera(
    builder: BenchmarkEnvBuilder,
    episode_id: int,
    *,
    resolution: int,
    **kwargs: Any,
) -> Any:
    """Construct one benchmark env with a high-resolution camera clone.

    RoboMME registers concrete task classes with Gymnasium, so the sensor
    property must be extended while ``gym.make`` constructs the environment.
    The original class property is restored immediately afterward.
    """

    if resolution <= 0:
        raise ValueError("grounding camera resolution must be positive")
    task_type = getattr(robomme_env, builder.env_id, None)
    if not isinstance(task_type, type):
        raise ValueError(f"RoboMME task class was not found: {builder.env_id!r}")
    original = getattr(task_type, "_default_sensor_configs", None)
    if not isinstance(original, property) or original.fget is None:
        raise TypeError(
            f"{builder.env_id}._default_sensor_configs must be a readable property"
        )
    had_own_property = "_default_sensor_configs" in task_type.__dict__
    own_property = task_type.__dict__.get("_default_sensor_configs")

    def sensor_configs(instance: Any) -> list[Any]:
        base_configs = list(original.fget(instance))
        if any(config.uid == GROUNDING_CAMERA_NAME for config in base_configs):
            raise RuntimeError(
                f"{builder.env_id} already defines {GROUNDING_CAMERA_NAME!r}"
            )
        base_camera = next(
            (config for config in base_configs if config.uid == "base_camera"),
            None,
        )
        if base_camera is None:
            raise RuntimeError(
                f"{builder.env_id} camera configuration has no 'base_camera'"
            )
        grounding_camera = replace(
            base_camera,
            uid=GROUNDING_CAMERA_NAME,
            width=resolution,
            height=resolution,
        )
        return [*base_configs, grounding_camera]

    setattr(task_type, "_default_sensor_configs", property(sensor_configs))
    try:
        return builder.make_env_for_episode(episode_id, **kwargs)
    finally:
        if had_own_property:
            setattr(task_type, "_default_sensor_configs", own_property)
        else:
            delattr(task_type, "_default_sensor_configs")


def _jsonable(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return _jsonable(asdict(value))
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "tolist") and not isinstance(value, (str, bytes)):
        return value.tolist()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(_jsonable(value), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _write_jsonl(path: Path, values: list[Mapping[str, Any]]) -> None:
    """Atomically replace a JSONL file so interrupted runs remain resumable."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            for value in values:
                stream.write(
                    json.dumps(_jsonable(value), ensure_ascii=False) + "\n"
                )
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _observation_ids(value: Any) -> list[str]:
    """Collect ordered observation/frame identifiers from planner inputs."""

    identifiers: list[str] = []

    def visit(item: Any) -> None:
        if isinstance(item, Mapping):
            observation_id = item.get("observation_id")
            if (
                isinstance(observation_id, str)
                and observation_id not in identifiers
            ):
                identifiers.append(observation_id)
            for nested in item.values():
                visit(nested)
        elif isinstance(item, (list, tuple)):
            for nested in item:
                visit(nested)

    visit(value)
    return identifiers


def _prediction_log(output: Mapping[str, Any], *, current_subgoal: str | None) -> dict[str, Any]:
    """Pair the subgoal under review with the verdict and next selection."""

    prediction: dict[str, Any] = {
        "current_subgoal": current_subgoal,
        "next_subgoal": output.get("next_subgoal"),
    }
    if "next_subgoal_id" in output:
        prediction["next_subgoal_id"] = output["next_subgoal_id"]
    if "status" in output:
        prediction.update(status=output["status"], failure_id=output.get("failure_id"))
    if "keyframe_description" in output:
        prediction.update({k: output[k] for k in _CAPTURE_FIELDS if k in output})
    grounding = output.get("grounding")
    targets = grounding.get("targets") if isinstance(grounding, Mapping) else None
    if isinstance(targets, Mapping):
        coordinates = {
            str(role): target.get("point_xy")
            for role, target in targets.items()
            if isinstance(target, Mapping) and target.get("point_xy") is not None
        }
        if coordinates:
            prediction["object_coordinates"] = coordinates
    return prediction


def _append_vlm_developer_call(
    path: Path,
    calls: list[dict[str, Any]],
    *,
    simulator_frame: int,
    planner_inputs: Mapping[str, Any],
    attempt: Mapping[str, Any],
    task_config: Mapping[str, Any] | None = None,
) -> None:
    """Write the intentionally minimal, human-readable per-request VLM log."""

    first_call_config = {}
    if not calls and task_config is not None:
        first_call_config = {
            "information_sources": task_config["planning"]["information_sources"],
            "keyframes": [
                {
                    "capture_mode": policy["capture_mode"],
                    "save_when": policy["save_when"],
                    "stop_when": policy.get("stop_when"),
                    "frame_count": policy["frame_count"],
                }
                for policy in task_config["keyframes"]
            ],
        }

    calls.append(
        {
            "phase": attempt.get("phase", "planning"),
            **{name: attempt[name] for name in (
                "decision_index", "vlm_latency_ms", "request_to_json_ms", "gripper_gate", "gate_verdict",
            )
               if name in attempt},
            **first_call_config,
            **({"recent_failures": planner_inputs.get("recent_failures", [])}
               if attempt.get("phase") == "followup_planning" else {}),
            "frames": {
                "current_simulator_frame": simulator_frame,
                "observation_ids": _observation_ids(attempt.get("image_inputs", planner_inputs)),
            },
            "prompt": _jsonable(attempt.get("messages", [])),
            "images": _jsonable(attempt.get("images", [])),
            "completed_subgoals": _jsonable(
                planner_inputs.get("task_state", [])
            ),
            "prediction": _prediction_log(
                attempt.get("output", {})
                if isinstance(attempt.get("output"), Mapping)
                else {},
                # The callback can run after commit, when memory already points at the next action.
                current_subgoal=planner_inputs.get("current_subgoal"),
            ),
            "validation_error": attempt.get("validation_error"),
            **(
                {"raw_response": attempt["raw_response"]}
                if attempt.get("validation_error") and "raw_response" in attempt else {}
            ),
            "description": (
                attempt.get("output", {}).get("description")
                if isinstance(attempt.get("output"), Mapping)
                else None
            ),
        }
    )
    separated = {
        f"================ CALL {index} ================": call
        for index, call in enumerate(calls)
    }
    _write_json(path, separated)


def _to_rgb(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    image = np.asarray(value)
    while image.ndim > 3 and image.shape[0] == 1:
        image = image[0]
    if image.ndim == 4:
        image = image[-1]
    if image.ndim != 3 or image.shape[-1] not in (3, 4):
        raise ValueError(f"expected HWC RGB image, got {image.shape}")
    image = image[..., :3]
    if image.dtype != np.uint8:
        if np.issubdtype(image.dtype, np.floating) and image.max() <= 1:
            image = image * 255
        image = np.clip(image, 0, 255).astype(np.uint8)
    return image


def _columns(value: Any) -> list[Any]:
    return list(value) if isinstance(value, (list, tuple)) else [value]


def _latest_observation(obs: Mapping[str, Any]) -> dict[str, Any]:
    latest = {}
    for key, value in obs.items():
        if isinstance(value, (list, tuple)):
            if value:
                latest[key] = value[-1]
        else:
            latest[key] = value
    return latest


def _release_columnar_observation(obs: Mapping[str, Any]) -> None:
    for value in obs.values():
        if isinstance(value, list):
            value.clear()


def _observation_pairs(obs: Mapping[str, Any]) -> list[tuple[np.ndarray, np.ndarray]]:
    fronts = _columns(obs["front_rgb_list"])
    wrists = _columns(obs["wrist_rgb_list"])
    count = min(len(fronts), len(wrists))
    if count < 1:
        raise ValueError("observation has no aligned front/wrist images")
    return [(_to_rgb(fronts[index]), _to_rgb(wrists[index])) for index in range(count)]


def _to_vector(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    return np.asarray(value, dtype=np.float32).reshape(-1)


def _observation_frame_count(obs: Mapping[str, Any]) -> int:
    """Return the number of complete front/wrist/state observation rows."""

    return min(
        len(_columns(obs.get("front_rgb_list", []))),
        len(_columns(obs.get("wrist_rgb_list", []))),
        len(_columns(obs.get("joint_state_list", []))),
        len(_columns(obs.get("gripper_state_list", []))),
    )


def _record_video_observations(
    recorder: RolloutRecorder,
    obs: Mapping[str, Any],
    *,
    subgoal: str | None,
    point_yx: tuple[int, int] | None = None,
    start_index: int = 0,
    end_index: int | None = None,
    is_video_demo: bool = False,
) -> int:
    fronts = _columns(obs.get("front_rgb_list", []))
    wrists = _columns(obs.get("wrist_rgb_list", []))
    joints = _columns(obs.get("joint_state_list", []))
    grippers = _columns(obs.get("gripper_state_list", []))
    frame_count = min(len(fronts), len(wrists), len(joints), len(grippers))
    start = min(max(int(start_index), 0), frame_count)
    end = (
        frame_count
        if end_index is None
        else min(max(int(end_index), start), frame_count)
    )
    for index in range(start, end):
        state = np.concatenate(
            [_to_vector(joints[index]), _to_vector(grippers[index])[:1]]
        ).astype(np.float32)
        recorder.record(
            image=_to_rgb(fronts[index]),
            wrist_image=_to_rgb(wrists[index]),
            state=state,
            action=None,
            is_video_demo=is_video_demo,
            subgoal=subgoal,
            point_yx=point_yx,
        )
    return end - start


def _record_reset_demonstration(
    recorder: RolloutRecorder,
    obs: Mapping[str, Any],
) -> int:
    """Record reset demonstration frames, excluding the execution initial state."""

    frame_count = _observation_frame_count(obs)
    if frame_count < 2:
        return 0
    return _record_video_observations(
        recorder,
        obs,
        subgoal="[demonstration]",
        end_index=frame_count - 1,
        is_video_demo=True,
    )


def _grounding_point_yx(grounding: Mapping[str, Any]) -> tuple[int, int] | None:
    targets = grounding.get("targets", {})
    if not isinstance(targets, Mapping):
        return None
    for target in targets.values():
        if not isinstance(target, Mapping):
            continue
        point = target.get("point_xy")
        if (
            isinstance(point, (list, tuple))
            and len(point) == 2
            and all(isinstance(value, (int, float)) for value in point)
        ):
            return int(round(point[1])), int(round(point[0]))
    return None


def _filename_text(value: str, *, limit: int = 100) -> str:
    normalized = "_".join(value.strip().split())
    safe = "".join(
        character if character.isalnum() or character in {"-", "_"} else "_"
        for character in normalized
    )
    return safe[:limit] or "unknown_goal"


def _sample_pairs(
    pairs: list[tuple[np.ndarray, np.ndarray]],
    maximum: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    if len(pairs) <= maximum:
        return pairs
    indices = np.linspace(0, len(pairs) - 1, maximum, dtype=int)
    return [pairs[int(index)] for index in indices]


def _task_goal(info: Mapping[str, Any]) -> str:
    value = info.get("task_goal")
    while isinstance(value, (list, tuple)):
        if not value:
            raise ValueError("environment task_goal is empty")
        value = value[0]
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"environment task_goal is invalid: {value!r}")
    return value.strip()


def _save_observation(
    directory: Path,
    *,
    observation_id: str,
    pair: tuple[np.ndarray, np.ndarray],
    include_wrist: bool,
    include_overall: bool = True,
) -> dict[str, Any]:
    directory.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {"observation_id": observation_id}
    for view, enabled, frame in (
        ("overall", include_overall, pair[0]),
        ("wrist", include_wrist, pair[1]),
    ):
        if not enabled:
            continue
        path = (directory / f"{observation_id}_{view}.png").resolve()
        iio.imwrite(path, frame)
        result[view] = {
            "image": "<image>",
            "image_path": str(path),
            "image_ref": observation_id if view == "overall" else f"{observation_id}_wrist",
        }
    return result


def _save_initial_planner_views(
    directory: Path,
    *,
    pairs: list[tuple[np.ndarray, np.ndarray]],
    memory: TaskMemory,
    maximum: int,
) -> list[dict[str, Any]]:
    goal_only = memory.information_sources == ("task_goal",)
    pairs = pairs[-1:] if goal_only else _sample_pairs(pairs, maximum)
    include_wrist = not goal_only and "wrist" in memory.task_config["verification"].get("views", [])
    result = []
    for index, pair in enumerate(pairs):
        observation_id = (
            "current_front"
            if index == len(pairs) - 1
            else f"initial_{index}_front"
        )
        result.append(
            _save_observation(
                directory,
                observation_id=observation_id,
                pair=pair,
                include_wrist=include_wrist,
            )
        )
    return result


def _save_followup_observations(
    directory: Path,
    verification: Mapping[str, Any],
    start: tuple[np.ndarray, np.ndarray],
    samples: deque[tuple[int, tuple[np.ndarray, np.ndarray]]],
    final: tuple[np.ndarray, np.ndarray],
    steps: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """One bounded window for every run. Each camera keeps its most recent k steps."""
    starts = []
    if verification["init_overall"] or verification["init_wrist"]:
        starts.append(_save_observation(
            directory, observation_id="subgoal_start_front" if verification["init_overall"] else "subgoal_start",
            pair=start, include_overall=bool(verification["init_overall"]),
            include_wrist=bool(verification["init_wrist"]),
        ))

    # Replace an aligned sample before appending current, so an earlier step
    # isn't evicted twice. The deque has capacity max(k_overall, k_wrist).
    if samples and samples[-1][0] == steps:
        samples.pop()
    samples.append((steps, final))
    recent = []
    current = {}
    for index, (step, pair) in enumerate(samples):
        rank = len(samples) - index - 1
        overall = rank < verification["k_overall"]
        name = f"recent_{index}" if rank else "current"
        item = _save_observation(
            directory, observation_id=f"{name}_front" if overall else name,
            pair=pair, include_overall=overall, include_wrist=rank < verification["k_wrist"],
        )
        if rank:
            item["action_step"] = step
            recent.append(item)
        else:
            current = item
    return starts, recent, current


def _check_followup_images(
    images: list[str], inputs: Mapping[str, Any], steps: int,
) -> dict[str, int]:
    """Audit the actual verifier attachments. Saved memory images have separate paths."""
    config = inputs["verification_parameters"]
    available = max(0, steps - 1) // config["interval"]
    actual = {}
    for view in ("overall", "wrist"):
        k = config[f"k_{view}"]
        for prefix, observations, expected in (
            ("init", inputs["subgoal_start_observations"], config[f"init_{view}"]),
            ("sliding", inputs["recent_observations"], min(max(k - 1, 0), available)),
            ("current", [inputs["current_observation"]], int(k > 0)),
        ):
            paths = [item[view]["image_path"] for item in observations if view in item]
            if len(paths) != expected or any(images.count(path) != 1 for path in paths):
                raise RuntimeError(f"VLM attachment mismatch for {prefix}_{view}, expected {expected}")
            actual[f"{prefix}_{view}"] = len(paths)
        actual[f"k_{view}"] = actual[f"sliding_{view}"] + actual[f"current_{view}"]
    return actual


def _render_value(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(_jsonable(value), ensure_ascii=False, indent=2)


def _render_image_input(value: Any, *, run_dir: Path) -> tuple[str, list[str]]:
    """Render run-relative image paths and resolve the ordered attachments for vLLM."""
    if isinstance(value, str):
        return value, []

    rendered = _jsonable(value)
    relative_paths: list[str] = []

    def shorten_paths(item: Any) -> None:
        if isinstance(item, dict):
            if item.get("image") == "<image>":
                image_path = item.get("image_path")
                if not isinstance(image_path, str):
                    raise ValueError("an <image> object is missing image_path")
                absolute_path = (run_dir / Path(image_path).expanduser()).resolve()
                relative_path = os.path.relpath(absolute_path, run_dir)
                item["image_path"] = relative_path
                relative_paths.append(relative_path)
            for key, child in item.items():
                if key not in {"image", "image_path"}:
                    shorten_paths(child)
        elif isinstance(item, list):
            for child in item:
                shorten_paths(child)

    shorten_paths(rendered)
    return (
        json.dumps(rendered, ensure_ascii=False, indent=2),
        [str(run_dir / path) for path in relative_paths],
    )


def _render_prompt_inputs(
    template: str, inputs: Mapping[str, Any], run_dir: Path,
) -> tuple[str, list[str]]:
    rendered: dict[str, str] = {}
    image_paths: list[str] = []
    formatter = string.Formatter()
    retained_keyframes = inputs.get("retained_keyframes")
    for _, field_name, _, _ in formatter.parse(template):
        if field_name is None:
            continue
        if field_name not in inputs:
            raise ValueError(f"planner input is missing {field_name!r}")
        if field_name in {"acceptance_criteria", "verification_result", "execution_context",
                          "planning_policy", "task_memory"}:
            # Text from a model cannot introduce extra vision tokens.
            rendered[field_name] = json.dumps(
                inputs[field_name], ensure_ascii=False, separators=(",", ":")
            ).replace("<image>", r"\u003cimage>")
            continue
        rendered[field_name], paths = _render_image_input(inputs[field_name], run_dir=run_dir)
        image_paths.extend(paths)
        if field_name == "saved_keyframe" and retained_keyframes:
            evidence, paths = _render_image_input(retained_keyframes, run_dir=run_dir)
            rendered[field_name] += "\n\nSaved evidence from other keyframe policies\n" + evidence
            image_paths.extend(paths)
    user_prompt = template.format_map(rendered)
    placeholder_count = user_prompt.count("<image>")
    if placeholder_count != len(image_paths):
        raise ValueError(
            f"planner prompt has {placeholder_count} image placeholders but "
            f"{len(image_paths)} paths"
        )
    return user_prompt, image_paths


def _build_verification_messages(
    task_config: Mapping[str, Any], inputs: Mapping[str, Any], run_dir: Path,
    *, memory_only: bool = False,
) -> tuple[list[dict[str, str]], list[str]]:
    write_memory = uses_text_keyframes(task_config) and inputs["keyframe_policy"]["capture_available"]
    mode = inputs["keyframe_policy"]["capture_mode"] if write_memory else None
    template = "\n\n".join(verification_sections(
        uses_keyframes=bool(task_config.get("keyframes")), write_memory=write_memory, memory_only=memory_only,
    ))
    user, paths = _render_prompt_inputs(template, inputs, run_dir)
    return [
        {"role": "system", "content": verification_prompt(capture_mode=mode, memory_only=memory_only)},
        {"role": "user", "content": user},
    ], paths


def _build_planner_messages(
    task_config: Mapping[str, Any],
    *,
    run_dir: Path,
    prompt_name: str,
    inputs: Mapping[str, Any],
    point_coordinate_space: str,
    contracts: GroundingContractRegistry,
    resolver: SubgoalResolver,
) -> tuple[list[dict[str, str]], list[str]]:
    prompt = task_config["vlm_prompts"][prompt_name]
    template = prompt["user_prompt_template"]
    system_prompt = prompt["system_prompt"]
    first_plan = prompt_name == "first_planning"
    policy = {k: task_config["planning"][k] for k in ("ordering_rules", "stop_condition")}
    user_prompt, image_paths = _render_prompt_inputs(template, {**inputs, "planning_policy": policy}, run_dir)
    system_prompt = render_grounding_prompt(
        system_prompt, task_config["subgoals"], contracts.contract, point_coordinate_space,
        use_instance_ids=not first_plan,
    )
    system_prompt += "\n\n" + render_subgoal_arguments(resolver, first_plan=first_plan)
    text_memory = uses_text_keyframes(task_config)
    if text_memory:
        if first_plan:
            system_prompt += "\n\n" + capture_prompt(inputs["keyframe_policy"]["capture_mode"])
        else:
            system_prompt += (
                "\n\nUse the supplied environment descriptions for identity, including transient cues "
                "that disappeared. Resolve motion in order. Ground only on the current view. "
                "Do not select frames or write memory."
            )
    elif "keyframe_policy" in inputs:
        system_prompt += (
            "\n\nUse the labeled keyframes from all supplied policies for planning. "
            "Each label identifies when that image was captured relative to execution. "
            "A transient cue shown in an earlier keyframe still counts as observed "
            "after it disappears from the current view. "
            "Apply keyframe_save only to the current keyframe_policy. "
            "Set keyframe_save to one supplied observation ID string or JSON null. "
            "Return keyframe_save=null when capture_available is false."
        )
    if first_plan:
        video_config = task_config.get("planning", {}).get("video_subgoal_list")
        if isinstance(video_config, Mapping) and video_config.get("description_instruction"):
            system_prompt += (
                "\n\nEvidence to retain in the ordered video-derived list\n"
                + video_config["description_instruction"]
            )
    else:
        system_prompt += "\n\n" + render_followup_output(
            uses_keyframes=bool(task_config.get("keyframes")) and not text_memory,
        )
    return (
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        image_paths,
    )


def _active_keyframe_policy(memory: TaskMemory) -> int:
    if not memory.uses_keyframes:
        return 0
    state = memory.load_state()
    for index, policy in enumerate(memory.keyframe_policies):
        value: Any = state if state else {}
        for part in str(policy["task_state_field"]).split("."):
            value = value.get(part) if isinstance(value, Mapping) else None
        if value is None:
            return index
        if policy["capture_mode"] == "sequence" and not sequence_closed(policy, value):
            return index
    return len(memory.keyframe_policies) - 1


def _observation_path_map(values: list[dict[str, Any]]) -> dict[str, str]:
    return {
        item["observation_id"]: item["overall"]["image_path"]
        for item in values
        if "overall" in item
    }


def _keyframe_capture_context(
    observation_id: str | None,
    *,
    planning_call: int,
    executed_subgoal_key: str | None = None,
) -> str | None:
    if observation_id is None:
        return None
    if executed_subgoal_key is None:
        when = (
            "at the start of execution, before any action"
            if observation_id == "current_front" else "during the demonstration"
        )
    elif observation_id == "subgoal_start_front":
        when = f"before execution of subgoal {executed_subgoal_key}"
    elif observation_id == "current_front":
        when = f"at the end of subgoal execution {executed_subgoal_key}"
    else:
        when = f"during execution of subgoal {executed_subgoal_key}"
    return f"{when} (selected in planning call {planning_call})"


def _text_capture(
    reply: Mapping[str, Any], policy: Mapping[str, Any], paths: Mapping[str, str],
) -> dict[str, Any]:
    """Validate before either the verdict or the plan can advance state."""
    fields = {"keyframe_save", "keyframe_description"}
    if policy["capture_mode"] == "sequence":
        fields.add("keyframe_stop_reached")
    if _CAPTURE_FIELDS.intersection(reply) != fields:
        raise ValueError(f"Expected capture fields: {sorted(fields)}")
    selected = reply["keyframe_save"]
    description = reply["keyframe_description"]
    stop = reply.get("keyframe_stop_reached", False)
    if type(stop) is not bool:
        raise ValueError("keyframe_stop_reached must be boolean")
    if selected is None:
        if description is not None or stop:
            raise ValueError("Without a frame, use null keyframe_description and no terminal event")
        return {}
    if not isinstance(selected, str) or selected not in paths or not policy["capture_available"]:
        raise ValueError(f"keyframe_save must be a supplied overall ID from {list(paths)} or null")
    if not isinstance(description, str) or not description.strip() or "<image>" in description:
        raise ValueError("keyframe_description must be nonempty plain text")
    return {"observation_id": selected, "description": description.strip(), "stop_reached": stop}


def _planner_environment_history(
    inputs: Mapping[str, Any], capture: Mapping[str, Any],
) -> list[dict[str, Any]] | None:
    """Present earlier policies first, without writer instructions or image references."""
    history = []
    for saved in [*inputs.get("retained_keyframes", []), inputs["saved_keyframe"]]:
        if not saved:
            continue
        for item in saved.get("observations", [saved]):
            history.append({
                "cue": saved["task_state_ref"].rsplit(".", 1)[-1],
                "when": item.get("capture_context", "earlier"),
                "description": item["description"],
            })
        if saved.get("stop_reached"):
            history[-1]["stop_reached"] = True
    if capture:
        history.append({
            "cue": inputs["keyframe_policy"]["task_state_field"].rsplit(".", 1)[-1],
            "when": "latest attempt", "description": capture["description"],
            **({"stop_reached": True} if capture["stop_reached"] else {}),
        })
    return history or None


def _validate_keyframe_candidate(
    output: Mapping[str, Any],
    policy: Mapping[str, Any],
    observation_paths: Mapping[str, str],
) -> None:
    selected = output.get("keyframe_save")
    if (
        isinstance(selected, str)
        and policy.get("capture_available")
        and selected not in observation_paths
    ):
        raise ValueError(
            f"keyframe_save must be one of {list(observation_paths)} or null; got {selected!r}"
        )


def _validate_next_grounding(
    memory: TaskMemory,
    contracts: GroundingContractRegistry,
    output: dict[str, Any],
    image_shape: tuple[int, int],
    point_coordinate_space: str,
    repair: Any | None = None,
    separate_grasp: Any | None = None,
) -> None:
    key = output.get("next_subgoal_key")
    if key == "STOP":
        output["grounding"] = {
            "status": "not_required",
            "image_ref": None,
            "targets": {},
        }
        return
    resolved = memory.resolver.resolve(
        subgoal_key=key,
        subgoal=output.get("next_subgoal"),
        arguments=output.get("arguments", {}),
    )
    # Check executor-owned arguments before committing the next action so a
    # malformed side or direction is retried as planning rather than executed.
    resolve_action_arguments(resolved.action_name, subgoal=resolved.subgoal, arguments=resolved.arguments)
    def validate(value: Any) -> dict[str, Any]:
        adapted = contracts.adapt_vlm_output(resolved.action_name, value, semantic_arguments=resolved.arguments)
        pixels = convert_vlm_grounding_to_pixels(
            adapted, image_shape=image_shape, coordinate_space=point_coordinate_space,
        )
        grounding = contracts.validate(resolved.action_name, pixels, image_shape=image_shape)
        if grounding["status"] == "ambiguous":
            raise ValueError("grounding is ambiguous; select a visible target")
        if grounding["status"] == "ok" and grounding["image_ref"] != "current_front":
            raise ValueError("grounding.image_ref must be current_front")
        return grounding

    if separate_grasp is not None:
        # Never accept a guessed point from a request that could not see current_front.
        contract = contracts.contract(resolved.action_name)
        if contract["mode"] == "vlm_points":
            output["grounding"] = separate_grasp(output, contract, validate)
        else:
            output["grounding"] = validate({"status": "not_required", "image_ref": None, "targets": {}})
        return

    try:
        output["grounding"] = validate(output.get("grounding"))
    except (TypeError, ValueError) as error:
        contract = contracts.contract(resolved.action_name)
        if repair is None or contract["mode"] != "vlm_points" or len(contract["targets"]) != 1:
            raise
        output["grounding"] = repair(output, contract, validate, error)


def _grasp_request(
    client: AgenticVLMClient,
    inputs: Mapping[str, Any],
    coordinate_space: str,
    episode_deadline: float,
    record_attempt: Any,
    *,
    run_dir: Path,
    separate_front: Any | None = None,
) -> Any:
    used = False

    def request(
        output: dict[str, Any], contract: Mapping[str, Any], validate: Any, error: Exception | None = None,
    ) -> dict[str, Any]:
        nonlocal used
        if used and error is not None:
            raise error
        used = True
        if separate_front is not None:
            context = {"task_goal": inputs["task_goal"], "current_observation": separate_front()}
        else:
            context = {
                key: inputs[key]
                for key in (
                    "task_goal", "current_observations", "subgoal_start_observations", "recent_observations",
                    "current_observation", "saved_keyframe", "retained_keyframes", "video_subgoal_list",
                )
                if key in inputs
            }
        # A grasp reference can live only in the arguments, outside the display
        # text. Bind it to this selection even when the request uses one view.
        if output.get("arguments"):
            context["selected_arguments"] = output["arguments"]
        rendered_context, images = _render_image_input(context, run_dir=run_dir)
        messages = [
            {"role": "system", "content": (
                "Locate the selected target on current_front. Use historical points only for identity. "
                "Return flat JSON with exactly point_xy and color_hint. "
                f"{coordinate_instruction(coordinate_space)} "
                'If unclear, return {"point_xy":null,"color_hint":null}.'
            )},
            {"role": "user", "content": (
                f"Grasp: {output['next_subgoal']}\n{grasp_requirements(contract)}\n{rendered_context}"
            )},
        ]
        reply, raw, latency, request_latency = client.infer_json(
            messages=messages, images=images, planning_phase="in_task_planning",
            timeout_seconds=_remaining_episode_seconds(episode_deadline),
        )
        grounding = None
        validation_error = None
        try:
            grounding = pack_grasp_repair_grounding(contract, reply)
            return validate(grounding)
        except (TypeError, ValueError) as repair_error:
            validation_error = str(repair_error)
            raise
        finally:
            record_attempt({
                "phase": "grasp_grounding" if separate_front is not None else "grasp_repair",
                "image_inputs": context,
                "messages": messages, "images": images, "raw_response": raw,
                "output": {"next_subgoal": output["next_subgoal"], "grounding": grounding},
                "vlm_latency_ms": latency, "request_to_json_ms": request_latency,
                "validation_error": validation_error,
            })

    return request


def _canonicalize_planner_subgoals(
    memory: TaskMemory,
    output: dict[str, Any],
    *,
    first_plan: bool,
) -> None:
    """Canonicalize in TaskMemory, then retain the same logged output object."""

    normalized = memory.canonicalize_planner_output(
        output,
        first_plan=first_plan,
    )
    output.clear()
    output.update(normalized)


def _infer_and_commit(
    *,
    client: AgenticVLMClient,
    messages: list[dict[str, str]],
    images: list[str],
    attempts: int,
    planning_phase: str,
    validate_and_commit: Any,
    attempt_callback: Any | None = None,
    episode_deadline: float | None = None,
) -> tuple[dict[str, Any], str, float, float]:
    last_error: Exception | None = None
    rejected_output: dict[str, Any] | None = None
    attempt = 0
    output_limit = client.max_tokens
    compact_init = False
    while attempt < attempts:
        attempt += 1
        request_messages = [dict(message) for message in messages]
        if compact_init:
            request_messages[0]["content"] += (
                "\n\nCompact Init response contract for this retry, once the example protocol permits "
                "submitting a task config: In vlm_prompts, return only system_prompt for first_planning "
                "and followup_planning. The harness supplies their user templates and the verifier. "
                "Put identity cues in object_roles and task-specific checks in subgoal acceptance. "
                "In each planning prompt list the configured subgoal keys and exact actions, "
                "then state only the current task's sequence, identity, memory, and recovery rules. "
                "Omit per-subgoal JSON examples and boilerplate grounding rules in these prompts; "
                "the harness supplies the runtime format. Keep the remaining task_config.v2 fields."
            )
        if isinstance(last_error, VLMJSONResponseError):
            reason = (
                "The previous reply hit the output limit. Keep the prompt strings concise while preserving the required fields. "
                if last_error.finish_reason == "length"
                else "The previous reply was not valid JSON. Escape quotes and line breaks inside JSON strings. "
            )
            request_messages[-1]["content"] += (
                "\n\n" + reason + "Start over and return one complete JSON object, not a continuation."
            )
        elif last_error is not None:
            correction = (
                "\n\nYour previous JSON was rejected by the trusted harness: "
                f"{type(last_error).__name__}: {last_error}.\n"
            )
            if planning_phase != "init_planning":
                correction += f"Rejected response data: {_render_value(rejected_output)}\n"
            correction += (
                "Correct the response using the supplied evidence and field rules. "
                "Return the complete JSON object only."
            )
            request_messages[-1]["content"] += correction.replace("<image>", r"\u003cimage>")
        request_timeout = (
            _remaining_episode_seconds(episode_deadline)
            if episode_deadline is not None
            else None
        )
        try:
            output, raw, latency, request_latency = client.infer_json(
                messages=request_messages,
                images=images,
                planning_phase=planning_phase,
                timeout_seconds=request_timeout,
                max_tokens=output_limit,
            )
        except Exception as error:
            if (
                episode_deadline is not None
                and time.monotonic() >= episode_deadline
            ):
                raise EpisodeTimeLimitReached(
                    "episode wall-clock limit reached during VLM request"
                ) from error
            if not isinstance(error, VLMJSONResponseError):
                raise
            if attempt_callback is not None:
                attempt_callback(
                    {
                        "attempt": attempt,
                        "messages": request_messages,
                        "images": images,
                        "output": None,
                        "raw_response": error.raw_response,
                        "vlm_latency_ms": error.vlm_latency_ms,
                        "request_to_json_ms": error.request_to_json_ms,
                        "finish_reason": error.finish_reason,
                        "max_tokens": output_limit,
                        "validation_error": f"{type(error).__name__}: {error}",
                    }
                )
            if planning_phase != "init_planning" or attempt == attempts:
                raise
            if error.finish_reason == "length":
                output_limit = client.init_length_retry_budget(output_limit)
                compact_init = True
            last_error = error
            rejected_output = None
            continue
        if episode_deadline is not None:
            _remaining_episode_seconds(episode_deadline)
        try:
            validate_and_commit(output, attempt)
        except (KeyError, TypeError, ValueError, RuntimeError) as error:
            if attempt_callback is not None:
                attempt_callback(
                    {
                        "attempt": attempt,
                        "messages": request_messages,
                        "images": images,
                        "output": output,
                        "raw_response": raw,
                        "vlm_latency_ms": latency,
                        "request_to_json_ms": request_latency,
                        "max_tokens": output_limit,
                        "validation_error": f"{type(error).__name__}: {error}",
                    }
                )
            if attempt == attempts or (type(last_error) is type(error) and str(last_error) == str(error)):
                raise
            last_error = error
            rejected_output = output
        else:
            if attempt_callback is not None:
                attempt_callback(
                    {
                        "attempt": attempt,
                        "messages": request_messages,
                        "images": images,
                        "output": output,
                        "raw_response": raw,
                        "vlm_latency_ms": latency,
                        "request_to_json_ms": request_latency,
                        "max_tokens": output_limit,
                        "validation_error": None,
                    }
                )
            return output, raw, latency, request_latency
    raise AssertionError("planner retry loop exited unexpectedly")


def _gripper_gate(finger_positions: Any) -> dict[str, Any]:
    """Measure closure for two fingers. Unknown readings must not imply a grasp."""
    gate = {
        "finger_positions_m": None,
        "closed_threshold_m": DEFAULT_GRIPPER_ENDPOINT_BUFFER,
        "fully_closed": None,
    }
    if finger_positions is None:
        return gate
    try:
        positions = _to_vector(finger_positions)
    except (TypeError, ValueError, OverflowError):
        return gate
    if positions.size != 2 or not np.isfinite(positions).all():
        return gate
    gate["finger_positions_m"] = positions.tolist()
    gate["fully_closed"] = bool(np.all(np.abs(positions) <= DEFAULT_GRIPPER_ENDPOINT_BUFFER))
    return gate


def _bin_transfer_verdict(gate: Mapping[str, Any]) -> dict[str, Any]:
    """Only called after a non-terminal transfer has finished normally."""
    positions = gate["finger_positions_m"]
    # Compare in the same precision as _gripper_gate, including at the endpoints.
    lower = np.float32(-DEFAULT_GRIPPER_ENDPOINT_BUFFER)
    upper = np.float32(DEFAULT_GRIPPER_OPEN_POSITION + DEFAULT_GRIPPER_ENDPOINT_BUFFER)
    if positions is None or any(not lower <= p <= upper for p in positions):
        raise RuntimeError(f"Missing or invalid pre-release finger positions for bin transfer: {positions}")
    if gate["fully_closed"]:
        return {
            "description": "Both fingers were fully closed before release.",
            "status": "failed", "failure_id": "empty_transfer",
        }
    return {
        "description": "Bin transfer completed with a gap between the fingers before release.",
        "status": "completed", "failure_id": None,
    }


def _infer_followup(
    *,
    client: AgenticVLMClient,
    memory: TaskMemory,
    task_config: Mapping[str, Any],
    inputs: Mapping[str, Any],
    run_dir: Path,
    contracts: GroundingContractRegistry,
    point_coordinate_space: str,
    attempts: int,
    episode_deadline: float,
    native_step: int,
    decision_index: int,
    policy_index: int,
    record_attempt: Any,
    commit: Any,
    finger_positions: Any = None,
    pre_release_finger_positions: Any = None,
) -> dict[str, Any]:
    """Verify the action before planning on the same frozen observation."""
    execution = memory.current_execution()
    if execution is None:
        raise RuntimeError("cannot verify after STOP")
    gate = None
    harness_verdict = None
    if execution["action_name"] == "solve_pickup":
        gate = _gripper_gate(finger_positions)
        if gate["fully_closed"]:
            harness_verdict = {
                "description": "Both fingers were fully closed after lifting.",
                "status": "failed", "failure_id": "empty_grasp",
            }
    elif execution["action_name"] == "solve_put_into_bin":
        gate = _gripper_gate(pre_release_finger_positions)
        gate["sample_phase"] = "before_release"
        harness_verdict = _bin_transfer_verdict(gate)
    gate_log = {"gripper_gate": gate} if gate is not None else {}

    timings = {
        phase: {"attempts": 0, "vlm_latency_ms": 0.0, "request_to_json_ms": 0.0}
        for phase in ("verification", "followup_planning")
    }

    decision: dict[str, Any] = {}

    def log_attempt(phase: str, item: dict[str, Any]) -> None:
        totals = timings[phase]
        totals["attempts"] += 1
        for key in ("vlm_latency_ms", "request_to_json_ms"):
            totals[key] += item[key]
        evidence = inputs
        if phase == "verification" and memory.text_keyframes:
            evidence = {k: inputs[k] for k in (
                "subgoal_start_observations", "recent_observations", "current_observation",
            )}
        if phase == "followup_planning" and (memory.text_keyframes or not memory.uses_keyframes):
            evidence = {"current_observation": planner_inputs["current_observation"]}
        if phase == "followup_planning" and not item.get("validation_error"):
            # Resolve ID-only predictions for the developer log without changing the model reply.
            fields = {k: decision[k] for k in ("next_subgoal_key", "next_subgoal", "arguments")}
            item = {**item, "output": {**item["output"], **fields}}
        record_attempt({**item, **gate_log, "phase": phase, "image_inputs": evidence})

    paths = _observation_path_map([
        *inputs["subgoal_start_observations"], *inputs["recent_observations"], inputs["current_observation"],
    ]) if memory.uses_keyframes else {}
    writing = memory.text_keyframes and inputs["keyframe_policy"]["capture_available"]
    capture: dict[str, Any] = {}
    memory_only = harness_verdict is not None and writing
    if memory_only:
        gate_log["memory_only"] = True

    def verify(reply: dict[str, Any], _attempt: int) -> None:
        update = _text_capture(reply, inputs["keyframe_policy"], paths) if writing else {}
        outcome = {k: v for k, v in reply.items() if not writing or k not in _CAPTURE_FIELDS}
        if memory_only:
            if outcome:
                raise ValueError("The gripper gate decided the outcome. Return only capture fields.")
        else:
            reply.update(memory.canonicalize_verification(outcome, execution))
        if not update:
            return
        sequence = (inputs["saved_keyframe"] or {}).get("observations")
        if (sequence and not update["stop_reached"]
                and sequence[-1]["description"] == update["description"]):
            return
        capture.update(update)

    if harness_verdict is not None:
        verdict = memory.canonicalize_verification(harness_verdict, execution)
        gate_log["gate_verdict"] = verdict
    if harness_verdict is not None and not writing:
        verification_raw = None
        counts = {f"{part}_{view}": 0 for view in ("overall", "wrist")
                  for part in ("init", "sliding", "current", "k")}
    else:
        messages, images = _build_verification_messages(task_config, inputs, run_dir, memory_only=memory_only)
        counts = _check_followup_images(images, inputs, native_step)
        response, verification_raw, _, _ = _infer_and_commit(
            client=client, messages=messages, images=images, attempts=attempts,
            planning_phase="verification", validate_and_commit=verify,
            attempt_callback=lambda item: log_attempt("verification", item),
            episode_deadline=episode_deadline,
        )
        if not memory_only:
            verdict = {k: response[k] for k in ("description", "status", "failure_id")}
    # Freeze one post-verdict preview for all retries. Only a valid plan writes state.
    preview = memory.planner_memory(execution, verdict)
    planner_inputs = {**inputs, "verification_result": verdict, "task_memory": preview}
    if memory.text_keyframes:
        for field in ("subgoal_start_observations", "recent_observations", "keyframe_policy", "retained_keyframes"):
            planner_inputs.pop(field, None)
        planner_inputs["saved_keyframe"] = _planner_environment_history(inputs, capture)
    single_view = memory.text_keyframes or memory.information_sources == ("task_goal",)
    if single_view and "overall" in inputs["current_observation"]:
        # Leave verifier evidence intact. Keep wrist-only camera experiments usable.
        planner_inputs["current_observation"] = {
            k: v for k, v in inputs["current_observation"].items() if k != "wrist"
        }
    messages, images = _build_planner_messages(
        task_config, run_dir=run_dir, prompt_name="followup_planning",
        inputs=planner_inputs,
        point_coordinate_space=point_coordinate_space, contracts=contracts, resolver=memory.resolver,
    )

    def plan(reply: dict[str, Any], _attempt: int) -> None:
        if verdict.keys() & reply.keys():
            raise ValueError("Return only the next plan. Omit description, status and failure_id.")
        if "next_subgoal_id" not in reply:
            raise ValueError("Select next_subgoal_id from task_memory or use NEW or STOP")
        if memory.text_keyframes and _CAPTURE_FIELDS.intersection(reply):
            raise ValueError("Return only the next plan. Omit all keyframe fields.")
        combined = memory.canonicalize_planner_output({**reply, **verdict}, first_plan=False)
        if memory.text_keyframes:
            combined["keyframe_save"] = capture.get("observation_id")
        elif combined.get("keyframe_save") is not None:
            description = reply.get("keyframe_description")
            if not isinstance(description, str) or not description.strip():
                raise ValueError("Saving a keyframe requires a non-empty keyframe_description")
        _validate_keyframe_candidate(combined, inputs.get("keyframe_policy", {}), paths)
        commit(combined, planner_inputs if memory.text_keyframes else inputs)
        decision.update(combined)

    plan_output, raw, _, _ = _infer_and_commit(
        client=client, messages=messages, images=images, attempts=attempts,
        planning_phase="in_task_planning", validate_and_commit=plan,
        attempt_callback=lambda item: log_attempt("followup_planning", item),
        episode_deadline=episode_deadline,
    )
    if memory.uses_keyframes and decision.get("keyframe_save") is not None:
        selected = decision["keyframe_save"]
        memory.save_keyframe_selection(
            keyframe_save=selected, observation_paths=paths, policy_index=policy_index,
            description=capture["description"] if memory.text_keyframes else plan_output["keyframe_description"],
            stop_reached=capture.get("stop_reached", False),
            capture_context=_keyframe_capture_context(
                selected, planning_call=decision_index, executed_subgoal_key=execution["subgoal_key"],
            ),
        )
    return {
        **({"environment_update": capture or None} if writing else {}),
        "view_counts": counts,
        "recent_failures": preview["recent_failures"],
        "task_memory": preview,
        "output": decision,
        "verification": {
            "output": verdict, "raw_response": verification_raw, **timings["verification"],
            "source": "gripper_gate" if harness_verdict is not None else "vlm", **gate_log,
        },
        "planning": {"output": plan_output, **timings["followup_planning"]},
        "raw_response": raw,
        "vlm_latency_ms": sum(t["vlm_latency_ms"] for t in timings.values()),
        "request_to_json_ms": sum(t["request_to_json_ms"] for t in timings.values()),
    }


def _decision_summary(
    memory: TaskMemory,
    output: Mapping[str, Any],
) -> dict[str, Any]:
    key = output.get("next_subgoal_key")
    grounding = _jsonable(output.get("grounding"))
    if key == "STOP":
        return {
            "next_subgoal_key": "STOP",
            "next_subgoal": "STOP",
            "action_name": None,
            "arguments": {},
            "grounding": grounding,
            "predicted_points_xy": {},
        }
    resolved = memory.resolver.resolve(
        subgoal_key=key,
        subgoal=output.get("next_subgoal"),
        arguments=output.get("arguments", {}),
    )
    targets = grounding.get("targets", {}) if isinstance(grounding, dict) else {}
    points = {
        role: target.get("point_xy")
        for role, target in targets.items()
        if isinstance(target, Mapping)
    }
    return {
        "next_subgoal_key": resolved.subgoal_key,
        "next_subgoal": resolved.subgoal,
        "action_name": resolved.action_name,
        "arguments": resolved.arguments,
        "grounding": grounding,
        "predicted_points_xy": points,
    }


def _write_information_source_artifacts(
    memory: TaskMemory,
    directory: Path,
) -> None:
    state = memory.load_state()
    if not state:
        return
    directory.mkdir(parents=True, exist_ok=True)
    if memory.uses_video_subgoal_list:
        sequence = [
            {
                "subgoal_key": item["subgoal_key"],
                "subgoal": item["subgoal"],
                "arguments": item.get("arguments", {}),
            }
            for item in state["plan"]["sequence"][:state["plan"]["initial_length"]]
        ]
        _write_json(directory / "video_subgoal_list.json", sequence)
    if memory.uses_keyframes:
        _write_json(
            directory / "keyframes.json",
            {
                "policies": memory.keyframe_policies,
                "persistent_facts": state.get("persistent_facts", {}),
            },
        )


def _describe_keyframe(
    *,
    client: AgenticVLMClient,
    run_dir: Path,
    policy: Mapping[str, Any],
    observation: Mapping[str, Any],
    attempts: int,
    episode_deadline: float | None = None,
    attempt_callback: Any | None = None,
) -> str:
    instruction = policy.get("description_instruction")
    rendered_observation, images = _render_image_input(observation, run_dir=run_dir)
    messages = [
        {
            "role": "system",
            "content": (
                "Describe one saved visual observation. Return JSON only with "
                "exactly one non-empty field named description. Follow the "
                "user's evidence instruction and do not infer hidden state."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Evidence instruction: {instruction}\n\n"
                "Observation:\n"
                f"{rendered_observation}"
            ),
        },
    ]
    description: str | None = None

    def validate(output: dict[str, Any], _attempt: int) -> None:
        nonlocal description
        value = next(
            (
                output.get(key)
                for key in ("description", "caption", "summary")
                if output.get(key) is not None
            ),
            None,
        )
        if not isinstance(value, str) or not value.strip():
            raise ValueError("keyframe description must be non-empty")
        description = value.strip()

    _infer_and_commit(
        client=client,
        messages=messages,
        images=images,
        attempts=attempts,
        planning_phase="auxiliary",
        validate_and_commit=validate,
        episode_deadline=episode_deadline,
        attempt_callback=attempt_callback,
    )
    if description is None:
        raise AssertionError("keyframe description was not produced")
    return description


def _generate_task_config(
    *,
    task: str,
    output_path: Path,
    client: AgenticVLMClient,
    use_examples: bool,
    example_mode: str,
    attempts: int,
    verification_k: int,
    verification_interval: int,
    attempt_log_path: Path,
) -> dict[str, Any]:
    effective_mode = example_mode if use_examples else "disabled"
    attempt_trace: dict[str, Any] = {
        "task": task,
        "planning_phase": "init_planning",
        "init_prompt_version": init_prompt_version(effective_mode),
        "example_mode": effective_mode,
        "attempts": [],
    }
    round_number = 0

    def record_attempt(attempt: Mapping[str, Any]) -> None:
        attempt_trace["attempts"].append(
            {
                "round": round_number,
                "attempt": attempt["attempt"],
                "output": attempt["output"],
                "raw_response": attempt["raw_response"],
                "vlm_latency_ms": attempt["vlm_latency_ms"],
                "request_to_json_ms": attempt["request_to_json_ms"],
                "usage": client.last_usage,
                "max_tokens": attempt["max_tokens"],
                "finish_reason": attempt.get("finish_reason"),
                "validation_error": attempt["validation_error"],
            }
        )
        _write_json(attempt_log_path, attempt_trace)

    def infer_round(messages: list[dict[str, str]], validate: Any) -> None:
        nonlocal round_number
        round_number += 1
        _infer_and_commit(
            client=client,
            messages=messages,
            images=[],
            attempts=attempts,
            planning_phase="init_planning",
            validate_and_commit=validate,
            attempt_callback=record_attempt,
        )

    config = run_init_planning(
        task_name=task,
        output_path=output_path,
        use_examples=use_examples,
        example_mode=example_mode,
        verification_k=verification_k,
        verification_interval=verification_interval,
        infer_round=infer_round,
    )
    _write_json(output_path, config)
    return config


def _flag(value: Any) -> bool:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    return bool(np.asarray(value).any())


def _save_masks(directory: Path, grounded: Any) -> dict[str, str]:
    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    for role, segmentation in grounded.masks.items():
        path = (directory / f"{role}.png").resolve()
        iio.imwrite(path, segmentation.mask.astype(np.uint8) * 255)
        paths[role] = str(path)
    return paths


def _save_grounding_input(directory: Path, frame: Any) -> Path:
    """Persist the aligned RGB-D camera inputs needed to replay F2G."""

    directory.mkdir(parents=True, exist_ok=True)
    path = (directory / "grounding_input.npz").resolve()
    np.savez_compressed(
        path,
        rgb=frame.rgb,
        depth=frame.depth,
        intrinsic=frame.intrinsic,
        world_to_camera=frame.world_to_camera,
        depth_scale=np.asarray(frame.depth_scale, dtype=np.float64),
    )
    return path


def _save_grounding_artifact(
    directory: Path,
    *,
    execution: Mapping[str, Any],
    effective_grounding: Mapping[str, Any],
    frame: Any,
    grounded: Any,
) -> dict[str, Any]:
    """Save backend predictions on the untouched grounding-camera RGB image.

    OpenCV masks are retained as standalone binary artifacts for replay and
    auditing, but are deliberately not painted into the prediction overlay.
    Location-only targets are drawn as point crosses and have no mask or F2G box.
    """

    mask_paths = _save_masks(directory, grounded)
    grounding_overlay_path = (directory / "grounding_overlay.png").resolve()

    predictions = []
    location_points: list[tuple[int, int]] = []
    for role, estimate in grounded.request.targets.items():
        segmentation = grounded.masks.get(role)
        if segmentation is None:
            location = estimate.metadata.get("location", {})
            depth_pixel = location.get("depth_pixel_xy")
            if isinstance(depth_pixel, (list, tuple)) and len(depth_pixel) == 2:
                location_points.append(
                    (int(round(depth_pixel[0])), int(round(depth_pixel[1])))
                )
            continue
        predictions.append(
            (
                np.asarray(estimate.metadata["T_cam_obj"], dtype=np.float64),
                np.asarray(estimate.size.xyz, dtype=np.float64),
                segmentation.point_xy,
            )
        )
    for role, estimates in grounded.request.target_sets.items():
        for index, estimate in enumerate(estimates):
            segmentation = grounded.masks[f"{role}_{index}"]
            predictions.append(
                (
                    np.asarray(estimate.metadata["T_cam_obj"], dtype=np.float64),
                    np.asarray(estimate.size.xyz, dtype=np.float64),
                    segmentation.point_xy,
                )
            )
    overlay = draw_grounding_overlay(
        frame.rgb,
        intrinsic=frame.intrinsic,
        predictions=predictions,
    )
    for x, y in location_points:
        x0, x1 = max(0, x - 8), min(overlay.shape[1], x + 9)
        y0, y1 = max(0, y - 8), min(overlay.shape[0], y + 9)
        if 0 <= y < overlay.shape[0]:
            overlay[y, x0:x1] = [255, 0, 255]
        if 0 <= x < overlay.shape[1]:
            overlay[y0:y1, x] = [255, 0, 255]
    iio.imwrite(grounding_overlay_path, overlay)
    overlay_paths = {"grounding_overlay": str(grounding_overlay_path)}
    _write_json(
        directory / "grounding.json",
        {
            "action_name": execution["action_name"],
            "subgoal_key": execution["subgoal_key"],
            "subgoal": execution["subgoal"],
            "arguments": execution["arguments"],
            "vlm_grounding": execution["grounding"],
            "grounding_camera_grounding": effective_grounding,
            "grounding_camera": {
                "name": GROUNDING_CAMERA_NAME,
                "width": int(frame.rgb.shape[1]),
                "height": int(frame.rgb.shape[0]),
            },
            "action_request": grounded.request,
            "masks": {
                role: {
                    "path": mask_paths[role],
                    "profile": segmentation.profile,
                    "confidence": segmentation.confidence,
                    "diagnostics": segmentation.diagnostics,
                }
                for role, segmentation in grounded.masks.items()
            },
            "overlays": overlay_paths,
        },
    )
    return {"masks": mask_paths, "overlays": overlay_paths}


def run_episode(
    *,
    task: str,
    episode_id: int,
    repeat_id: int,
    args: argparse.Namespace,
    task_config: dict[str, Any],
    verification: dict[str, Any],
    client: AgenticVLMClient,
    run_dir: Path,
) -> dict[str, Any]:
    episode_started = time.monotonic()
    episode_deadline = episode_started + args.max_episode_seconds
    repeat_dir = run_dir / task / f"repeat_{repeat_id}"
    episode_dir = repeat_dir / "images" / f"ep_{episode_id}"
    memory_dir = repeat_dir / "task_memory" / f"ep_{episode_id}"
    grounding_dir = repeat_dir / "grounding" / f"ep_{episode_id}"
    source_dir = repeat_dir / "information_sources" / f"ep_{episode_id}"
    videos_dir = repeat_dir / "videos"
    episode_log_path = repeat_dir / "episode_log" / f"ep_{episode_id}.json"
    legacy_video_episode_dir = videos_dir / f"ep_{episode_id}"
    example_dir = repeat_dir / "example"
    vlm_log_path = repeat_dir / "vlm_logs" / f"{task}_ep_{episode_id}.json"
    for stale_dir in (
        episode_dir,
        memory_dir,
        grounding_dir,
        source_dir,
        legacy_video_episode_dir,
    ):
        if stale_dir.exists():
            shutil.rmtree(stale_dir)
    for stale_video in videos_dir.glob(f"{task}_ep_{episode_id}_*.mp4"):
        stale_video.unlink()
    if episode_log_path.exists():
        episode_log_path.unlink()
    if vlm_log_path.exists():
        vlm_log_path.unlink()
    legacy_readable_log = vlm_log_path.with_name(
        f"{task}_ep_{episode_id}_readable.txt"
    )
    if legacy_readable_log.exists():
        legacy_readable_log.unlink()
    episode_dir.mkdir(parents=True)
    vlm_developer_calls: list[dict[str, Any]] = []
    record: dict[str, Any] = {
        "task": task,
        "episode_id": episode_id,
        "repeat_id": repeat_id,
        "max_episode_seconds": args.max_episode_seconds,
        "status": "error",
        "termination_reason": None,
        "task_goal": None,
        "decisions": [],
        "artifacts": {
            "episode_log": str(episode_log_path.resolve()),
            "vlm_log": str(vlm_log_path.resolve()),
            "image_dir": str(episode_dir.resolve()),
            "task_memory_dir": str(memory_dir.resolve()),
            "grounding_dir": str(grounding_dir.resolve()),
            "information_sources_dir": str(source_dir.resolve()),
            "video": None,
            "example": None,
        },
    }
    runtime: OraclePlusPlannerRuntime | None = None
    recorder: RolloutRecorder | None = None
    example_recorder: RolloutRecorder | None = None
    try:
        _remaining_episode_seconds(episode_deadline)
        builder = BenchmarkEnvBuilder(
            env_id=task,
            dataset="test",
            action_space="joint_angle",
            gui_render=False,
            max_steps=args.max_steps,
        )
        env = _make_env_with_grounding_camera(
            builder,
            episode_id,
            resolution=args.grounding_camera_resolution,
            max_steps=args.max_steps,
            include_front_depth=True,
            include_front_camera_extrinsic=True,
            include_front_camera_intrinsic=True,
        )
        verification_k = verification["k"]
        verification_stride = verification["interval"]
        retained = verification_k * verification_stride + 1
        runtime = OraclePlusPlannerRuntime(
            env,
            task,
            gui_render=False,
            max_retained_steps=retained,
        )
        obs, info = runtime.reset()
        _remaining_episode_seconds(episode_deadline)
        task_goal = _task_goal(info)
        record["task_goal"] = task_goal
        recorder = RolloutRecorder(
            videos_dir,
            task_goal,
            fps=30,
            streaming=True,
        )
        reset_frame_count = _observation_frame_count(obs)
        if reset_frame_count:
            _record_video_observations(
                recorder,
                obs,
                subgoal="[initializing...]",
                start_index=reset_frame_count - 1,
            )
        example_recorder = RolloutRecorder(
            example_dir,
            task_goal,
            fps=30,
            streaming=True,
        )
        example_frame_count = _record_reset_demonstration(example_recorder, obs)
        record["example_video_frame_count"] = example_frame_count
        record["example_video_fps"] = 30
        if example_frame_count:
            example_filename = (
                f"{task}_ep_{episode_id}_example_"
                f"{_filename_text(task_goal)}.mp4"
            )
            example_path = example_dir / example_filename
            try:
                example_recorder.save_video(example_filename)
                record["artifacts"]["example"] = str(example_path.resolve())
            except Exception as example_video_error:
                record["example_video_error"] = (
                    f"{type(example_video_error).__name__}: "
                    f"{example_video_error}"
                )
        registry = build_action_registry()
        executor = ActionExecutor(runtime, registry)
        contracts = GroundingContractRegistry.from_catalog(ACTION_CATALOG_PATH)
        pipeline = GroundingPipeline(
            f2g_client=F2GClient(
                base_url=args.f2g_url,
                timeout_s=min(
                    120.0,
                    _remaining_episode_seconds(episode_deadline),
                ),
                input_size=(
                    args.grounding_camera_resolution,
                    args.grounding_camera_resolution,
                ),
            )
        )
        memory = TaskMemory(
            memory_dir,
            task_config,
            set(registry),
        )
        initial_pairs = _observation_pairs(obs)
        call_dir = episode_dir / "call_0"
        initial_observations = _save_initial_planner_views(
            call_dir, pairs=initial_pairs, memory=memory, maximum=args.max_initial_observations,
        )
        # Keep both cameras for the verifier's baseline even with an overall-only first plan.
        current_pair = initial_pairs[-1]
        del initial_pairs
        policy_index = _active_keyframe_policy(memory)
        first_inputs = memory.build_first_planning_inputs(
            task_goal=task_goal,
            current_observations=initial_observations,
            keyframe_policy_index=policy_index,
        )
        messages, images = _build_planner_messages(
            task_config,
            run_dir=run_dir,
            prompt_name="first_planning",
            inputs=first_inputs,
            point_coordinate_space=args.vlm_point_coordinate_space,
            contracts=contracts,
            resolver=memory.resolver,
        )
        image_shape = current_pair[0].shape[:2]
        if image_shape != VLM_GROUNDING_IMAGE_SHAPE:
            raise RuntimeError(
                "VLM grounding input must be a 256x256 current overall image, "
                f"but the runtime produced {image_shape}"
            )

        initial_paths = _observation_path_map(initial_observations)

        initial_capture = {}

        def commit_first(output: dict[str, Any], _attempt: int) -> None:
            nonlocal initial_capture
            if memory.text_keyframes:
                initial_capture = _text_capture(output, first_inputs["keyframe_policy"], initial_paths)
            _canonicalize_planner_subgoals(memory, output, first_plan=True)
            _validate_keyframe_candidate(output, first_inputs.get("keyframe_policy", {}), initial_paths)
            _validate_next_grounding(
                memory,
                contracts,
                output,
                image_shape,
                args.vlm_point_coordinate_space,
                repair=repair_first_grasp,
            )
            memory.commit_first_plan(task_goal=task_goal, planner_output=output)
            if memory.text_keyframes:
                output["keyframe_description"] = initial_capture.get("description")
                if first_inputs["keyframe_policy"]["capture_mode"] == "sequence":
                    output["keyframe_stop_reached"] = initial_capture.get("stop_reached", False)

        first_call_frame = int(
            getattr(runtime.env.unwrapped, "elapsed_steps", 0)
        )

        def record_first_attempt(attempt: dict[str, Any]) -> None:
            _append_vlm_developer_call(
                vlm_log_path,
                vlm_developer_calls,
                simulator_frame=first_call_frame,
                planner_inputs=first_inputs,
                attempt=attempt,
                task_config=task_config,
            )

        repair_first_grasp = _grasp_request(
            client, first_inputs, args.vlm_point_coordinate_space, episode_deadline, record_first_attempt,
            run_dir=run_dir,
        )
        first_output, raw, latency, request_latency = _infer_and_commit(
            client=client,
            messages=messages,
            images=images,
            attempts=args.planner_attempts,
            planning_phase="in_task_planning",
            validate_and_commit=commit_first,
            attempt_callback=record_first_attempt,
            episode_deadline=episode_deadline,
        )
        if memory.uses_keyframes:
            selected_id = first_output.get("keyframe_save")
            selected = next(
                (
                    item
                    for item in initial_observations
                    if item["observation_id"] == selected_id
                ),
                None,
            )
            if memory.text_keyframes:
                description = initial_capture.get("description")
            elif selected is not None:
                keyframe_log_inputs = {
                    "current_observation": selected,
                    "task_state": [],
                }

                def record_keyframe_attempt(attempt: dict[str, Any]) -> None:
                    _append_vlm_developer_call(
                        vlm_log_path,
                        vlm_developer_calls,
                        simulator_frame=first_call_frame,
                        planner_inputs=keyframe_log_inputs,
                        attempt=attempt,
                    )

                description = _describe_keyframe(
                    client=client,
                    run_dir=run_dir,
                    policy=memory.keyframe_policies[policy_index],
                    observation=selected,
                    attempts=args.planner_attempts,
                    episode_deadline=episode_deadline,
                    attempt_callback=record_keyframe_attempt,
                )
            else:
                description = None
            memory.save_keyframe_selection(
                keyframe_save=selected_id,
                observation_paths=initial_paths,
                description=description,
                policy_index=policy_index,
                capture_context=_keyframe_capture_context(selected_id, planning_call=0),
                stop_reached=initial_capture.get("stop_reached", False),
            )
        _write_information_source_artifacts(memory, source_dir)
        first_resolution = _decision_summary(memory, first_output)
        record["decisions"].append(
            {
                "call": 0,
                "type": "first_planning",
                **({"environment_update": initial_capture or None} if memory.text_keyframes else {}),
                "output": first_output,
                "raw_response": raw,
                "decision": first_resolution,
                "vlm_latency_ms": latency,
                "request_to_json_ms": request_latency,
            }
        )

        current_obs: Mapping[str, Any] = _latest_observation(obs)
        _release_columnar_observation(obs)
        terminal_action_status: str | None = None
        terminal_action_evaluation: dict[str, Any] | None = None
        decision_limit_reached = False
        for decision_index in range(1, args.max_decisions + 1):
            _remaining_episode_seconds(episode_deadline)
            execution = memory.current_execution()
            if execution is None:
                break
            point_yx = _grounding_point_yx(execution["grounding"])
            _record_video_observations(
                recorder,
                current_obs,
                subgoal=execution["subgoal"],
                point_yx=point_yx,
            )
            raw_observation = runtime.env.unwrapped.get_obs()
            frame = camera_frame_from_maniskill(
                raw_observation,
                camera_name=GROUNDING_CAMERA_NAME,
                depth_scale=args.depth_scale,
                image_ref="current_front",
            )
            expected_grounding_shape = (
                args.grounding_camera_resolution,
                args.grounding_camera_resolution,
            )
            if frame.rgb.shape[:2] != expected_grounding_shape:
                raise RuntimeError(
                    f"{GROUNDING_CAMERA_NAME} produced {frame.rgb.shape[:2]}, "
                    f"expected {expected_grounding_shape}"
                )
            policy_rgb = _to_rgb(current_obs["front_rgb_list"])
            effective_grounding = remap_grounding_points(
                execution["grounding"],
                source_shape=policy_rgb.shape[:2],
                target_shape=frame.rgb.shape[:2],
            )
            if "depth_statistics" not in record:
                record["depth_statistics"] = depth_statistics(frame)
                record["grounding_camera"] = {
                    "name": GROUNDING_CAMERA_NAME,
                    "configured_resolution": args.grounding_camera_resolution,
                    "native_shape": list(frame.rgb.shape[:2]),
                    "policy_camera_shape": list(policy_rgb.shape[:2]),
                    "f2g_input_size": [
                        args.grounding_camera_resolution,
                        args.grounding_camera_resolution,
                    ],
                }
            active_call_index = decision_index - 1
            grounding_call_dir = grounding_dir / f"call_{active_call_index}"
            _save_grounding_input(grounding_call_dir, frame)
            pipeline.f2g_client = replace(
                pipeline.f2g_client,
                timeout_s=min(
                    120.0,
                    _remaining_episode_seconds(episode_deadline),
                ),
            )
            try:
                grounded = pipeline.build_action_request(
                    action_name=execution["action_name"],
                    grounding=effective_grounding,
                    frame=frame,
                    arguments=resolve_action_arguments(
                        execution["action_name"],
                        subgoal=execution["subgoal"],
                        arguments=execution["arguments"],
                    ),
                )
            except Exception as error:
                if time.monotonic() >= episode_deadline:
                    raise EpisodeTimeLimitReached(
                        "episode wall-clock limit reached during grounding"
                    ) from error
                raise
            _remaining_episode_seconds(episode_deadline)
            grounding_artifacts = _save_grounding_artifact(
                grounding_call_dir,
                execution=execution,
                effective_grounding=effective_grounding,
                frame=frame,
                grounded=grounded,
            )
            memory.record_action_started()
            # The newest of the k distinct action steps is the current observation.
            recent_samples: deque[tuple[int, tuple[np.ndarray, np.ndarray]]] = deque(
                maxlen=verification_k
            )
            native_step = 0

            def collect_step(step: Any) -> None:
                nonlocal native_step
                _remaining_episode_seconds(episode_deadline)
                native_step += 1
                _record_video_observations(
                    recorder,
                    step[0],
                    subgoal=execution["subgoal"],
                    point_yx=point_yx,
                )
                if native_step % verification_stride == 0:
                    recent_samples.append((native_step, _observation_pairs(step[0])[-1]))

            action_result = executor.execute(
                grounded.request,
                step_callback=collect_step,
            )
            _remaining_episode_seconds(episode_deadline)
            native_execution = executor.last_execution
            if native_execution is None:
                raise RuntimeError("ActionExecutor did not retain native execution")
            final_pair = _observation_pairs(native_execution.obs_batch)[-1]
            memory.record_action_finished(runtime_status=action_result.status)
            current_obs = _latest_observation(native_execution.obs_batch)
            _release_columnar_observation(native_execution.obs_batch)

            # Match Oracle Plus: a stopped native execution is terminal for the
            # episode. In particular, never ask the VLM to retry after timeout;
            # the environment has already reached its terminal boundary.
            if action_result.stopped:
                if action_result.status not in ROBOMME_EPISODE_STATUSES:
                    raise RuntimeError(
                        "Stopped RoboMME action returned a non-terminal status: "
                        f"{action_result.status!r}"
                    )
                terminal_action_status = action_result.status
                terminal_action_evaluation = {
                    "source": "terminal_action_result",
                    "status": action_result.status,
                    "stopped": action_result.stopped,
                    "info": _jsonable(action_result.info),
                }
                terminal_execution = {
                    "executed": execution,
                    "action_result": _jsonable(action_result),
                    "mask_paths": grounding_artifacts["masks"],
                    "overlay_paths": grounding_artifacts["overlays"],
                }
                record["decisions"][-1]["terminal_execution"] = (
                    terminal_execution
                )
                record["status"] = terminal_action_status
                record["termination_reason"] = (
                    f"environment_{terminal_action_status}"
                )
                current_pair = final_pair
                break

            call_dir = episode_dir / f"call_{decision_index}"
            start_observations, sliding_observations, current_observation = _save_followup_observations(
                call_dir, verification, current_pair, recent_samples, final_pair, native_step,
            )
            current_image_shape = final_pair[0].shape[:2]
            if current_image_shape != VLM_GROUNDING_IMAGE_SHAPE:
                raise RuntimeError(
                    "VLM grounding input must be a 256x256 current overall "
                    f"image, but the runtime produced {current_image_shape}"
                )
            policy_index = _active_keyframe_policy(memory)
            follow_inputs = memory.build_followup_inputs(
                verification_parameters=verification,
                subgoal_start_observations=start_observations,
                recent_observations=sliding_observations,
                current_observation=current_observation,
                keyframe_policy_index=policy_index,
            )
            grasp_request = None

            def commit_followup(output: dict[str, Any], planner_inputs: Mapping[str, Any]) -> None:
                nonlocal grasp_request
                if grasp_request is None:
                    grasp_request = _grasp_request(
                        client, planner_inputs, args.vlm_point_coordinate_space, episode_deadline,
                        record_followup_attempt, run_dir=run_dir,
                        separate_front=save_grounding_front if separate_grasp else None,
                    )
                # Keep the separate request's coordinates out of planning logs and retries.
                execution_output = dict(output) if separate_grasp else output
                _validate_next_grounding(
                    memory,
                    contracts,
                    execution_output,
                    current_image_shape,
                    args.vlm_point_coordinate_space,
                    repair=None if separate_grasp else grasp_request,
                    separate_grasp=grasp_request if separate_grasp else None,
                )
                memory.commit_followup(execution_output)

            followup_call_frame = int(
                getattr(runtime.env.unwrapped, "elapsed_steps", 0)
            )

            def record_followup_attempt(attempt: dict[str, Any]) -> None:
                _append_vlm_developer_call(
                    vlm_log_path,
                    vlm_developer_calls,
                    simulator_frame=followup_call_frame,
                    planner_inputs=follow_inputs,
                    attempt={**attempt, "decision_index": decision_index},
                )

            def save_grounding_front() -> dict[str, Any]:
                return _save_observation(
                    call_dir / "grasp_grounding", observation_id="current_front",
                    pair=final_pair, include_wrist=False,
                )

            separate_grasp = verification["separate_grasp_grounding"]
            followup = _infer_followup(
                client=client, memory=memory, task_config=task_config, inputs=follow_inputs,
                run_dir=run_dir, contracts=contracts, point_coordinate_space=args.vlm_point_coordinate_space,
                attempts=args.planner_attempts, episode_deadline=episode_deadline, native_step=native_step,
                record_attempt=record_followup_attempt, commit=commit_followup,
                decision_index=decision_index, policy_index=policy_index,
                finger_positions=current_obs.get("gripper_state_list"),
                pre_release_finger_positions=action_result.info.get("pre_release_finger_positions_m"),
            )
            record.setdefault("view_counts", []).append({
                "call": decision_index, "action_steps": native_step, **followup.pop("view_counts"),
            })
            output = followup["output"]
            _write_information_source_artifacts(memory, source_dir)
            decision_output = output
            if separate_grasp and (next_execution := memory.current_execution()) is not None:
                decision_output = {**output, "grounding": next_execution["grounding"]}
            resolution = _decision_summary(memory, decision_output)
            record["decisions"].append(
                {
                    "call": decision_index,
                    "type": "followup_planning",
                    "executed": execution,
                    "action_result": _jsonable(action_result),
                    **followup,
                    "decision": resolution,
                    "mask_paths": grounding_artifacts["masks"],
                    "overlay_paths": grounding_artifacts["overlays"],
                }
            )
            current_pair = final_pair
            if memory.current_execution() is None:
                break
        else:
            decision_limit_reached = True

        if terminal_action_status is not None:
            record["status"] = terminal_action_status
            record["evaluation"] = terminal_action_evaluation
            record["termination_reason"] = f"environment_{terminal_action_status}"
        else:
            _remaining_episode_seconds(episode_deadline)
            evaluation = runtime.env.unwrapped.evaluate(solve_complete_eval=True)
            record["evaluation"] = _jsonable(evaluation)
            if _flag(evaluation.get("success", False)):
                record["status"] = "success"
                record["termination_reason"] = "environment_success"
            elif _flag(evaluation.get("fail", False)):
                record["status"] = "fail"
                record["termination_reason"] = "environment_fail"
            elif decision_limit_reached:
                record["status"] = "timeout"
                record["termination_reason"] = "planner_decision_limit"
            elif memory.current_execution() is None:
                record["status"] = "fail"
                record["termination_reason"] = "vlm_stop_without_env_terminal"
            else:
                record["status"] = "error"
                record["termination_reason"] = (
                    "planner_exit_without_env_terminal"
                )
                record["error"] = (
                    "RuntimeError: evaluator exited without a terminal state"
                )
    except EpisodeTimeLimitReached:
        record["status"] = "timeout"
        record["termination_reason"] = "episode_time_limit"
    except Exception as error:
        record["status"] = "error"
        record["termination_reason"] = "execution_exception"
        record["error"] = f"{type(error).__name__}: {error}"
        record["traceback"] = traceback.format_exc()
    finally:
        record["elapsed_seconds"] = time.monotonic() - episode_started
        try:
            if recorder is not None:
                record["video_frame_count"] = recorder.frame_count
                record["video_fps"] = recorder.fps
                record["video_duration_seconds"] = (
                    recorder.frame_count / recorder.fps
                )
            if recorder is not None and (
                recorder.has_frames or recorder.stream_error is not None
            ):
                video_filename = (
                    f"{task}_ep_{episode_id}_{record['status']}_"
                    f"{_filename_text(record['task_goal'] or 'unknown')}.mp4"
                )
                video_path = videos_dir / video_filename
                try:
                    recorder.save_video(video_filename)
                    record["artifacts"]["video"] = str(video_path.resolve())
                except Exception as video_error:
                    record["video_error"] = (
                        f"{type(video_error).__name__}: {video_error}"
                    )
        finally:
            if recorder is not None:
                recorder.total_images.clear()
                recorder.close()
            if example_recorder is not None:
                example_recorder.total_images.clear()
                example_recorder.close()
            if runtime is not None:
                try:
                    runtime.close()
                except Exception as cleanup_error:
                    record["cleanup_error"] = (
                        f"{type(cleanup_error).__name__}: {cleanup_error}"
                    )
            gc.collect()
    if record["status"] not in ROBOMME_EPISODE_STATUSES:
        invalid_status = record["status"]
        record["status"] = "error"
        record["termination_reason"] = "invalid_episode_status"
        record["error"] = (
            "Agentic evaluator produced a status outside the RoboMME contract: "
            f"{invalid_status!r}"
        )
    _write_json(episode_log_path, record)
    return record


def main() -> None:
    args = parse_args()
    tasks = _tasks(args.tasks)
    episode_ids = _episode_ids(args.episode_ids) or list(range(args.num_episodes))
    for name, value in (
        ("num_episodes", args.num_episodes),
        ("num_repeats", args.num_repeats),
        ("max_steps", args.max_steps),
        ("max_decisions", args.max_decisions),
        ("max_episode_seconds", args.max_episode_seconds),
        ("history_size", args.history_size),
        ("history_stride", args.history_stride),
        ("max_initial_observations", args.max_initial_observations),
        ("planner_attempts", args.planner_attempts),
        ("grounding_camera_resolution", args.grounding_camera_resolution),
        ("vlm_max_tokens", args.vlm_max_tokens),
        ("vlm_init_retry_max_tokens", args.vlm_init_retry_max_tokens),
        ("vlm_model_context_limit", args.vlm_model_context_limit),
    ):
        if value < 1:
            raise ValueError(f"{name} must be positive")
    if not tasks:
        raise ValueError("--tasks must contain at least one task")
    if len(tasks) != len(set(tasks)):
        raise ValueError("--tasks must not contain duplicate task names")
    if args.depth_scale <= 0:
        raise ValueError("depth_scale must be positive")
    if not 1 <= args.vlm_port <= 65535:
        raise ValueError("vlm_port must be between 1 and 65535")

    run_dir = (args.save_dir / args.run_name).expanduser().resolve()
    shared = args.shared_init_dir.expanduser().resolve() if args.shared_init_dir else None
    if shared is not None and (shared == run_dir or run_dir in shared.parents):
        raise ValueError("--shared-init-dir must be outside the run directory")
    if run_dir.exists() and args.overwrite:
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    pre_eval_gpu = json.loads(
        args.pre_eval_gpu_snapshot.read_text(encoding="utf-8")
    )
    _write_json(run_dir / "pre_eval_gpu.json", pre_eval_gpu)
    _status("[agentic] evaluation started")
    client = AgenticVLMClient(
        args.vlm_host,
        args.vlm_port,
        model_name=args.vlm_model,
        model_path=args.vlm_model_path,
        max_tokens=args.vlm_max_tokens,
        init_retry_max_tokens=args.vlm_init_retry_max_tokens,
        model_context_limit=args.vlm_model_context_limit,
    )
    if client.server_metadata.get("protocol") != "agentic_vllm_openai_v1":
        raise RuntimeError(f"wrong VLM protocol: {client.server_metadata}")
    f2g_health = F2GClient(base_url=args.f2g_url).health()
    example_mode = args.task_config_example_mode if args.use_task_config_examples else "disabled"
    requested_config = {
        "agentic_version": AGENTIC_VERSION,
        "recent_failure_limit": RECENT_FAILURE_LIMIT,
        "pickup_gripper_gate": {"closed_threshold_m": DEFAULT_GRIPPER_ENDPOINT_BUFFER},
        "bin_transfer_gripper_gate": {
            "sample_phase": "before_release", "closed_threshold_m": DEFAULT_GRIPPER_ENDPOINT_BUFFER,
        },
        "compact_colored_segmentation": {
            "method": "color_depth_flood_fill", "max_depth_jump_m": DEFAULT_COMPACT_DEPTH_JUMP_M,
        },
        "acceptance_knowledge_sha256": knowledge_sha256(),
        "tasks": tasks,
        "episode_ids": episode_ids,
        "num_repeats": args.num_repeats,
        "max_steps": args.max_steps,
        "max_decisions": args.max_decisions,
        "max_episode_seconds": args.max_episode_seconds,
        "history_size": args.history_size,
        "history_stride": args.history_stride,
        "depth_scale": args.depth_scale,
        "grounding_camera_resolution": args.grounding_camera_resolution,
        "init_prompt_version": init_prompt_version(example_mode),
        "use_task_config_examples": args.use_task_config_examples,
        "task_config_example_mode": example_mode,
        "vlm_model_name": client.server_metadata.get("model_name"),
        "vlm_model_path": client.server_metadata.get("model_path"),
        "vlm_max_tokens": client.server_metadata.get("max_tokens"),
        "vlm_init_retry_max_tokens": client.init_retry_max_tokens,
        "vlm_model_context_limit": client.model_context_limit,
        "vlm_point_coordinate_space": args.vlm_point_coordinate_space,
        "f2g_checkpoint": f2g_health.get("checkpoint"),
    }
    run_config_path = run_dir / "run_config.json"
    requested_config["camera_options"] = _camera_options(args)
    requested_config["max_initial_observations"] = args.max_initial_observations
    requested_config["planner_attempts"] = args.planner_attempts
    if shared is not None:
        requested_config["shared_init_dir"] = str(shared)
        _record_shared_init(shared, args.run_name, requested_config)
    if run_config_path.exists() and not args.overwrite:
        existing_config = json.loads(run_config_path.read_text(encoding="utf-8"))
        config_was_migrated = False
        if "task_config_example_mode" not in existing_config:
            existing_config["task_config_example_mode"] = (
                "embedded" if existing_config.get("use_task_config_examples", True) else "disabled"
            )
            config_was_migrated = True
        if "max_subgoal_attempts" in existing_config:
            existing_config.pop("max_subgoal_attempts")
            config_was_migrated = True
        for key in (
            "vlm_point_coordinate_space", "max_episode_seconds",
            "vlm_init_retry_max_tokens", "vlm_model_context_limit",
        ):
            if key not in existing_config:
                existing_config[key] = requested_config[key]
                config_was_migrated = True
        if existing_config != requested_config:
            raise RuntimeError(
                "resume configuration differs from run_config.json; choose a "
                "new RUN_NAME or set OVERWRITE=true"
            )
        if config_was_migrated:
            _write_json(run_config_path, existing_config)
    else:
        _write_json(run_config_path, requested_config)

    records_path = run_dir / "episodes.jsonl"
    completed: set[tuple[int, str, int]] = set()
    records: list[dict[str, Any]] = []
    init_failures: dict[str, dict[str, Any]] = {}
    if records_path.exists() and not args.overwrite:
        for line in records_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            records.append(record)
            if record.get("status") != "error":
                completed.add(
                    (record["repeat_id"], record["task"], record["episode_id"])
                )
    requested_by_task = {
        task: [
            (repeat_id, task, episode_id)
            for repeat_id in range(1, args.num_repeats + 1)
            for episode_id in episode_ids
        ]
        for task in tasks
    }
    remaining = sum(key not in completed for keys in requested_by_task.values() for key in keys)
    timed_episodes = 0
    episode_seconds = 0.0
    for task, requested in requested_by_task.items():
        task_completed = sum(key in completed for key in requested)
        if task_completed == len(requested):
            continue
        progress = tqdm(
            total=len(requested),
            initial=task_completed,
            desc=task,
            file=STATUS_STREAM,
            dynamic_ncols=True,
            bar_format=(
                "{desc}: {n_fmt}/{total_fmt} |{bar}| {percentage:3.0f}%{postfix}"
            ),
            postfix=_eval_eta(remaining, timed_episodes, episode_seconds),
        )
        try:
            local_path = run_dir / "task_configs" / f"{task}.json"
            path = shared / f"base_{task}.json" if shared else local_path
            init_log_path = (shared or run_dir) / "vlm_logs" / f"{task}_init_planning.json"
            try:
                task_config = None
                if path.exists():
                    config = json.loads(path.read_text(encoding="utf-8"))
                    catalog = json.loads(ACTION_CATALOG_PATH.read_text(encoding="utf-8"))
                    try:
                        task_config = validate_task_config(config, catalog, task_name=task)
                    except (ValueError, TypeError) as error:
                        if task_completed or shared:
                            raise ValueError(f"cached config is invalid; use a fresh directory: {error}") from error
                        _status(f"[agentic] {task}: regenerating invalid cached config: {error}")
                    else:
                        _status(f"[agentic] {task}: reusing init planning configuration")
                if task_config is None:
                    task_config = _generate_task_config(
                        task=task,
                        output_path=path,
                        client=client,
                        use_examples=args.use_task_config_examples,
                        example_mode=args.task_config_example_mode,
                        attempts=args.planner_attempts,
                        verification_k=args.history_size,
                        verification_interval=args.history_stride,
                        attempt_log_path=init_log_path,
                    )
                    _status(f"[agentic] {task}: init planning finished")
                if shared:
                    _pin_shared_plan(path, task)
                    if local_path.exists() and json.loads(local_path.read_text(encoding="utf-8")) != task_config:
                        raise ValueError("shared Init plan changed; use a fresh directory")
                    _write_json(local_path, task_config)
                verification = followup_verification_parameters(task_config["verification"], **_camera_options(args))
                _write_json(run_dir / "verification" / f"{task}.json", verification)
            except (ValueError, TypeError) as error:
                remaining -= len(requested) - task_completed
                progress.set_postfix_str(_eval_eta(remaining, timed_episodes, episode_seconds), refresh=False)
                init_failures[task] = {
                    "error": f"{type(error).__name__}: {error}",
                    "unrun_episodes": len(requested) - task_completed,
                    "init_log": str(init_log_path) if init_log_path.is_file() else None,
                }
                _status(f"[agentic] {task}: init planning failed: {init_failures[task]['error']}")
                continue
            for repeat_id, task_name, episode_id in requested:
                key = (repeat_id, task_name, episode_id)
                if key in completed:
                    continue

                episode_start = time.monotonic()
                record = run_episode(
                    task=task_name,
                    episode_id=episode_id,
                    repeat_id=repeat_id,
                    args=args,
                    task_config=task_config,
                    verification=verification,
                    client=client,
                    run_dir=run_dir,
                )
                records = [
                    item
                    for item in records
                    if (
                        item["repeat_id"],
                        item["task"],
                        item["episode_id"],
                    )
                    != key
                ]
                records.append(record)
                records.sort(
                    key=lambda item: (
                        item["repeat_id"],
                        item["task"],
                        item["episode_id"],
                    )
                )
                _write_jsonl(records_path, records)
                episode_seconds += time.monotonic() - episode_start
                timed_episodes += 1
                remaining -= 1
                progress.set_postfix_str(_eval_eta(remaining, timed_episodes, episode_seconds), refresh=False)
                progress.update(1)
                if record["status"] == "error":
                    error_text = " ".join(
                        str(record.get("error", "unknown episode error")).split()
                    )
                    _status(
                        f"[agentic] {task_name}: repeat {repeat_id}, episode "
                        f"{episode_id} error: {error_text[:400]}"
                    )
        finally:
            progress.close()

    metrics = client.metrics()
    success_metrics = summarize_episode_success(records)
    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "framework": "agentic_opencv_f2g_oracle_actions",
        "agentic_version": requested_config["agentic_version"],
        "recent_failure_limit": requested_config["recent_failure_limit"],
        "pickup_gripper_gate": requested_config["pickup_gripper_gate"],
        "bin_transfer_gripper_gate": requested_config["bin_transfer_gripper_gate"],
        "compact_colored_segmentation": requested_config["compact_colored_segmentation"],
        "acceptance_knowledge_sha256": requested_config["acceptance_knowledge_sha256"],
        "tasks": tasks,
        "episode_ids": episode_ids,
        "num_repeats": args.num_repeats,
        "max_episode_seconds": args.max_episode_seconds,
        **success_metrics,
        "environments": {
            "vlm": "vllm",
            "f2g": "f2g",
            "simulation": "robomme",
        },
        "gpu_before_eval": pre_eval_gpu,
        "vlm": metrics,
        "vlm_init_retry_max_tokens": client.init_retry_max_tokens,
        "vlm_model_context_limit": client.model_context_limit,
        "f2g": f2g_health,
        "depth_scale": args.depth_scale,
        "grounding_camera_resolution": args.grounding_camera_resolution,
        "vlm_point_coordinate_space": args.vlm_point_coordinate_space,
        "init_prompt_version": init_prompt_version(example_mode),
        "task_config_example_mode": example_mode,
        "init_failures": init_failures,
    }
    _write_json(run_dir / "summary.json", summary)
    client.close()
    error_count = success_metrics["status_counts"].get("error", 0)
    _status(
        f"[agentic] evaluation complete: {success_metrics['successes']}/{len(records)} successful, "
        f"{error_count} errors"
    )
    if error_count or init_failures:
        _status(
            f"[agentic] evaluation failed: {error_count} episode error(s); "
            f"{len(init_failures)} task(s) failed init; details: {run_dir / 'summary.json'}"
        )
        raise SystemExit(1)


if __name__ == "__main__":
    main()
