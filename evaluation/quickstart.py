#!/usr/bin/env python3
"""Verify SeeChem's bundled examples or score a benchmark prediction file."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
SCORER = HERE / "scoring" / "score_mixed_outputs.py"
EXAMPLES = HERE.parent / "examples" / "smoke"


def score(predictions, metadata, output):
    subprocess.run(
        [sys.executable, str(SCORER), "--outputs", str(predictions),
         "--scoring", str(metadata), "--out-dir", str(output)],
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--scoring", type=Path)
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()
    if args.predictions or args.scoring or args.out_dir:
        if not all((args.predictions, args.scoring, args.out_dir)):
            parser.error("--predictions, --scoring, and --out-dir are required together")
        score(args.predictions, args.scoring, args.out_dir)
        return

    for line in (EXAMPLES / "eval.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        for image in row["image_paths"]:
            if not (EXAMPLES / image).is_file():
                raise FileNotFoundError(image)
    with TemporaryDirectory() as directory:
        output = Path(directory)
        score(EXAMPLES / "predictions.jsonl", EXAMPLES / "scoring.json", output)
        expected = json.loads((EXAMPLES / "expected.json").read_text(encoding="utf-8"))
        result = json.loads((output / "metrics_summary.json").read_text(encoding="utf-8"))
        actual = {key: result[key] for key in expected}
        actual["overall"] = {key: result["overall"][key] for key in expected["overall"]}
        if actual != expected:
            raise SystemExit(f"Smoke test failed: expected {expected}, got {actual}")
        print(json.dumps(actual, indent=2))
        print("SeeChem smoke test passed.")


if __name__ == "__main__":
    main()
