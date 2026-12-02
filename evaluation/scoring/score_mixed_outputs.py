#!/usr/bin/env python3
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def normalize_scalar(value, case_sensitive=True):
    if value is None:
        return None
    text = str(value).strip()
    return text if case_sensitive else text.lower()


def extract_output_text(record):
    for key in ("model_output", "raw_response", "response", "prediction", "text", "output"):
        value = record.get(key)
        if value is not None:
            return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    if "parsed_output" in record:
        return json.dumps(record["parsed_output"], ensure_ascii=False)
    return ""


def parse_json_object(record):
    if record.get("inference_error"):
        return {}, False
    if isinstance(record.get("parsed_output"), dict):
        return record["parsed_output"], True
    text = extract_output_text(record).strip()
    try:
        value = json.loads(text)
        return (value, isinstance(value, dict))
    except Exception:
        pass
    match = re.search(r"\{.*\}", text, re.S)
    if match:
        try:
            value = json.loads(match.group(0))
            return (value, isinstance(value, dict))
        except Exception:
            return {}, False
    return {}, False


def schema_valid(parsed, schema):
    if not isinstance(parsed, dict) or not isinstance(schema, dict):
        return False
    if schema.get("type") != "object":
        return False
    required = schema.get("required") or []
    properties = schema.get("properties") or {}
    for key in required:
        if key not in parsed:
            return False
    for key, rules in properties.items():
        if key not in parsed or not isinstance(rules, dict):
            continue
        value = parsed[key]
        if rules.get("type") == "string" and not isinstance(value, str):
            return False
        if "enum" in rules and value not in rules["enum"]:
            return False
        if "pattern" in rules and re.fullmatch(rules["pattern"], str(value)) is None:
            return False
    return True


def flatten_fields(value, prefix=""):
    if isinstance(value, dict):
        for key, item in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            yield from flatten_fields(item, path)
    elif isinstance(value, list):
        yield prefix, [str(item).strip() for item in value]
    else:
        yield prefix, normalize_scalar(value, case_sensitive=True)


def compare_structured(prediction, gold):
    gold_fields = dict(flatten_fields(gold))
    pred_fields = dict(flatten_fields(prediction))
    if not gold_fields:
        return False, 0, 0
    matched = 0
    for key, gold_value in gold_fields.items():
        pred_value = pred_fields.get(key)
        if isinstance(gold_value, list):
            if isinstance(pred_value, list) and [str(x) for x in pred_value] == [str(x) for x in gold_value]:
                matched += 1
        elif normalize_scalar(pred_value, True) == normalize_scalar(gold_value, True):
            matched += 1
    return matched == len(gold_fields), matched, len(gold_fields)


def score_record(meta, output_record):
    parsed, parseable = parse_json_object(output_record)
    eval_type = meta["eval_type"]
    result = {
        "sample_id": meta["sample_id"],
        "task": meta.get("task"),
        "layer": meta.get("layer"),
        "eval_type": eval_type,
        "parseable": parseable,
        "schema_valid": False,
        "correct": False,
        "field_correct": 0,
        "field_total": 0,
    }
    if output_record.get("inference_error"):
        if eval_type in {"mcq", "enum", "atom_id", "fill_blank"}:
            result["field_total"] = 1
        else:
            result["field_total"] = len(dict(flatten_fields(meta["gold"])))
        return result
    if not parseable:
        return result
    result["schema_valid"] = schema_valid(parsed, meta.get("schema"))
    if eval_type == "mcq":
        pred = normalize_scalar(parsed.get("answer"), True)
        gold = normalize_scalar(meta["gold"], True)
        result["correct"] = pred == gold
        result["field_correct"] = int(result["correct"])
        result["field_total"] = 1
    elif eval_type in {"enum", "atom_id", "fill_blank"}:
        if isinstance(meta.get("gold"), dict):
            keys = list(meta["gold"].keys())
            key = keys[0] if keys else "answer"
            pred = normalize_scalar(parsed.get(key), False)
            gold = normalize_scalar(meta["gold"].get(key), False)
        elif "atom_id" in parsed or (meta.get("original_eval_type") == "atom_id"):
            pred = normalize_scalar(parsed.get("atom_id"), False)
            gold = normalize_scalar(meta["gold"], False)
        else:
            pred = normalize_scalar(parsed.get("answer"), False)
            gold = normalize_scalar(meta["gold"], False)
        result["correct"] = pred == gold
        result["field_correct"] = int(result["correct"])
        result["field_total"] = 1
    else:
        exact, field_correct, field_total = compare_structured(parsed, meta["gold"])
        result["correct"] = exact
        result["field_correct"] = field_correct
        result["field_total"] = field_total
    return result


def summarize(rows):
    def group_summary(group_rows):
        total = len(group_rows)
        correct = sum(1 for row in group_rows if row["correct"])
        parseable = sum(1 for row in group_rows if row["parseable"])
        schema_valid_count = sum(1 for row in group_rows if row.get("schema_valid"))
        field_correct = sum(row["field_correct"] for row in group_rows)
        field_total = sum(row["field_total"] for row in group_rows)
        accuracy = correct / total if total else None
        parseable_rate = parseable / total if total else None
        schema_valid_rate = schema_valid_count / total if total else None
        field_accuracy = field_correct / field_total if field_total else None
        return {
            "total": total,
            "correct": correct,
            "accuracy": accuracy,
            "sample_accuracy": accuracy,
            "parseable": parseable,
            "parseable_rate": parseable_rate,
            "schema_valid": schema_valid_count,
            "schema_valid_rate": schema_valid_rate,
            "field_correct": field_correct,
            "field_total": field_total,
            "field_accuracy": field_accuracy,
            "field_aware_score": field_accuracy,
        }
    summary = {"overall": group_summary(rows), "by_eval_type": {}, "by_task_layer": {}, "by_task_layer_eval_type": {}}
    by_eval = defaultdict(list)
    by_task_layer = defaultdict(list)
    by_task_layer_eval_type = defaultdict(list)
    for row in rows:
        by_eval[row["eval_type"]].append(row)
        by_task_layer[(row.get("task"), row.get("layer"))].append(row)
        by_task_layer_eval_type[(row.get("task"), row.get("layer"), row.get("eval_type"))].append(row)
    summary["by_eval_type"] = {key: group_summary(value) for key, value in sorted(by_eval.items())}
    summary["by_task_layer"] = {f"{task}::{layer}": group_summary(value) for (task, layer), value in sorted(by_task_layer.items())}
    summary["by_task_layer_eval_type"] = {f"{task}::{layer}::{eval_type}": group_summary(value) for (task, layer, eval_type), value in sorted(by_task_layer_eval_type.items())}
    return summary


def main():
    parser = argparse.ArgumentParser(description="Deterministic scorer for chem_core_mixed_autoscore_v1 outputs.")
    parser.add_argument("--outputs", required=True, help="Model output JSONL with sample_id and model_output/raw_response/parsed_output.")
    parser.add_argument("--scoring", required=True, help="Scoring metadata JSON.")
    parser.add_argument("--out-dir", required=True, help="Output directory for scored records and summary.")
    args = parser.parse_args()

    scoring = json.load(open(args.scoring, "r", encoding="utf-8"))
    outputs = {row["sample_id"]: row for row in load_jsonl(args.outputs) if row.get("sample_id")}
    rows = []
    missing = []
    for meta in scoring:
        sid = meta["sample_id"]
        if sid not in outputs:
            missing.append(sid)
            rows.append({
                "sample_id": sid,
                "task": meta.get("task"),
                "layer": meta.get("layer"),
                "eval_type": meta.get("eval_type"),
                "parseable": False,
                "schema_valid": False,
                "correct": False,
                "field_correct": 0,
                "field_total": 0,
                "missing_output": True,
            })
            continue
        scored = score_record(meta, outputs[sid])
        scored["missing_output"] = False
        scored["inference_failed"] = bool(outputs[sid].get("inference_error"))
        rows.append(scored)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "sample_scores.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    summary = summarize(rows)
    summary["inference_failure_count"] = sum(row.get("inference_failed", False) for row in rows)
    summary["missing_output_count"] = len(missing)
    summary["missing_output_sample_ids"] = missing[:1000]
    (out_dir / "metrics_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with (out_dir / "metrics_by_task_layer.csv").open("w", encoding="utf-8", newline="") as handle:
        fieldnames = ["task_layer", "total", "correct", "accuracy", "sample_accuracy", "parseable", "parseable_rate", "schema_valid", "schema_valid_rate", "field_correct", "field_total", "field_accuracy", "field_aware_score"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for key, value in summary["by_task_layer"].items():
            writer.writerow({"task_layer": key, **value})
    with (out_dir / "metrics_by_task_layer_eval_type.csv").open("w", encoding="utf-8", newline="") as handle:
        fieldnames = ["task_layer_eval_type", "total", "correct", "accuracy", "sample_accuracy", "parseable", "parseable_rate", "schema_valid", "schema_valid_rate", "field_correct", "field_total", "field_accuracy", "field_aware_score"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for key, value in summary["by_task_layer_eval_type"].items():
            writer.writerow({"task_layer_eval_type": key, **value})


if __name__ == "__main__":
    main()
