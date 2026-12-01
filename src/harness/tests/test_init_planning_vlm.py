"""Standalone init-planning VLM test.

Start either supported model in the shared vLLM environment first, for example:
    micromamba activate vllm
    vllm serve /data/public/qwen/Qwen3-VL-30B-A3B-Instruct-FP8 \
        --served-model-name qwen3vl-30b --port 8000

Then run this client from the repository root in the evaluation environment:
    micromamba activate robomme
    python src/harness/tests/test_init_planning_vlm.py

Set VLM_MODEL_NAME, VLM_MODEL_PATH, VLM_HOST, or VLM_PORT when the server uses
different values. This test needs no simulator or VLA policy server. On success,
the output JSON contains both ``task_config`` and ``run_metrics``.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from harness.init_planning import build_init_planning_messages  # noqa: E402
from harness.init_planning import prepare_generated_task_config  # noqa: E402
from harness.scene_memory import SCENE_MEMORY_CONFIG_VERSION  # noqa: E402
from harness.vlm_client import AgenticVLMClient  # noqa: E402


# -----------------------------------------------------------------------------
# Test settings: edit this block before running.
# -----------------------------------------------------------------------------

# Available TASK_NAME values (copy one quoted name into TASK_NAME below):
# "BinFill"
# "StopCube"
# "PickXtimes"
# "SwingXtimes"
# "ButtonUnmask"
# "VideoUnmask"
# "VideoUnmaskSwap"
# "ButtonUnmaskSwap"
# "PickHighlight"
# "VideoRepick"
# "VideoPlaceButton"
# "VideoPlaceOrder"
# "MoveCube"
# "InsertPeg"
# "PatternLock"
# "RouteStick"
TASK_NAME = "ButtonUnmaskSwap"
USE_TASK_CONFIG_EXAMPLE = True

OUTPUT_DIRECTORY = REPO_ROOT / "runs" / "tests" / "agentic_method" / "init_planning"
OUTPUT_FILE_NAME = f"{TASK_NAME}_task_config_scene_memory.json"
VLM_MODEL_PATH = Path(
    os.environ.get(
        "VLM_MODEL_PATH",
        "/data/public/qwen/Qwen3-VL-30B-A3B-Instruct-FP8",
    )
)
VLM_MODEL_NAME = os.environ.get("VLM_MODEL_NAME", "qwen3vl-30b")
VLM_HOST = os.environ.get("VLM_HOST", "127.0.0.1")
VLM_PORT = int(os.environ.get("VLM_PORT", "8000"))
MAX_NEW_TOKENS = 8192


def main() -> None:
    program_started_at = time.perf_counter()
    output_path = (OUTPUT_DIRECTORY / OUTPUT_FILE_NAME).resolve()
    messages, action_catalog = build_init_planning_messages(
        task_name=TASK_NAME,
        output_path=output_path,
        use_examples=USE_TASK_CONFIG_EXAMPLE,
    )

    print(f"Task: {TASK_NAME}")
    print(f"Prompt variant: {'with' if USE_TASK_CONFIG_EXAMPLE else 'without'} config example")
    print(f"Model: {VLM_MODEL_NAME} ({VLM_MODEL_PATH.expanduser().resolve()})")
    print(f"Output: {output_path}")
    print(f"Connecting to vLLM at http://{VLM_HOST}:{VLM_PORT}...")
    client = AgenticVLMClient(
        VLM_HOST,
        VLM_PORT,
        model_name=VLM_MODEL_NAME,
        model_path=str(VLM_MODEL_PATH),
        max_tokens=MAX_NEW_TOKENS,
    )
    try:
        config, raw_response, vlm_latency_ms, request_to_json_ms = (
            client.infer_json(
                messages=messages,
                images=[],
                planning_phase="init_planning",
            )
        )
        try:
            if config.get("schema_version") != SCENE_MEMORY_CONFIG_VERSION:
                raise ValueError(f"init planning must return {SCENE_MEMORY_CONFIG_VERSION}")
            config = prepare_generated_task_config(config, action_catalog, task_name=TASK_NAME)
        except (KeyError, TypeError, ValueError):
            print("VLM returned JSON, but task-config validation failed. Raw response:")
            print(raw_response)
            raise
        artifact = {
            "task_config": config,
            "run_metrics": {
                "program_elapsed_seconds": round(
                    time.perf_counter() - program_started_at, 3
                ),
                "vlm": client.metrics(),
            },
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(artifact, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"VLM latency: {vlm_latency_ms:.1f} ms")
        print(f"Request-to-JSON latency: {request_to_json_ms:.1f} ms")
        print(f"Task config and run metrics written: {output_path}")
    finally:
        client.close()


if __name__ == "__main__":
    main()
