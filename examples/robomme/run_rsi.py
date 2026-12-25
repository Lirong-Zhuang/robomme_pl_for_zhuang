"""Preview the Evolution Agent input from an existing evaluation, read-only."""

import argparse
import json
from pathlib import Path
import sys


def main() -> None:
    from harness.rsi.controller import preview_review

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--episode-id", type=int, help="Include one full episode trace")
    parser.add_argument("--repeat-id", type=int, default=1)
    args = parser.parse_args()
    try:
        messages = preview_review(
            args.run_dir, args.task, episode_id=args.episode_id, repeat_id=args.repeat_id,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(messages, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    main()
