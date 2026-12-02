#!/usr/bin/env python3
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path



NO_EXTRA_TEXT = "\n".join([
    "Do not include explanations.",
    "Do not include markdown.",
    "Do not wrap the answer in a code block.",
    "Do not include any text outside the JSON object.",
])


def load_jsonl(path):
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def object_template(schema):
    required = schema.get("required") or list((schema.get("properties") or {}).keys())
    return {key: "..." for key in required}


def fill_prompt(question, schema, kind, allowed_set=None):
    if kind == "fill_blank":
        lines = [question.strip(), "", "Fill in the blank."]
        if allowed_set:
            lines += ["Allowed answers:", json.dumps(allowed_set, ensure_ascii=False)]
    else:
        lines = [
            question.strip(),
            "",
            "Fill in each blank field.",
            "Use the field names exactly as shown.",
        ]
    lines += [
        "Return exactly one JSON object with this format:",
        json.dumps(object_template(schema), ensure_ascii=False),
        NO_EXTRA_TEXT,
    ]
    return "\n".join(lines)


def schema_fields(schema):
    return schema.get("required") or list((schema.get("properties") or {}).keys())


def convert_payload(row, meta):
    old_type = row["eval_type"]
    new = dict(row)
    source_trace = dict(new.get("source_trace") or {})
    source_trace["v1_2_original_eval_type"] = old_type
    source_trace["v1_2_protocol"] = "choice_or_fillblank"
    new["source_trace"] = source_trace
    question = new.get("question") or ""
    schema = (meta or {}).get("schema") or (new.get("output_contract") or {}).get("schema") or {}
    if old_type == "mcq":
        new["eval_type"] = "mcq"
        return new
    if old_type == "enum":
        allowed = (((meta or {}).get("schema") or {}).get("properties") or {}).get("answer", {}).get("enum")
        new["eval_type"] = "fill_blank"
        new["prompt"] = fill_prompt(question, schema, "fill_blank", allowed)
        new["output_contract"] = {
            "type": "fill_blank_json_object",
            "schema": schema,
            "answer_field": "answer",
            "allowed_set": allowed,
        }
        return new
    if old_type == "atom_id":
        new["eval_type"] = "fill_blank"
        new["prompt"] = fill_prompt(question, schema, "fill_blank")
        new["output_contract"] = {
            "type": "fill_blank_json_object",
            "schema": schema,
            "answer_field": "atom_id",
        }
        return new
    fields = schema_fields(schema)
    if len(fields) <= 1:
        new["eval_type"] = "fill_blank"
        new["prompt"] = fill_prompt(question, schema, "fill_blank")
        new["output_contract"] = {
            "type": "fill_blank_json_object",
            "schema": schema,
            "answer_field": fields[0] if fields else None,
        }
        return new
    new["eval_type"] = "fill_table"
    new["prompt"] = fill_prompt(question, schema, "fill_table")
    new["output_contract"] = {
        "type": "fill_table_json_object",
        "schema": schema,
        "fields": fields,
    }
    return new


def convert_meta(row):
    old_type = row["eval_type"]
    new = dict(row)
    new["original_eval_type"] = old_type
    if old_type == "mcq":
        return new
    if old_type in {"enum", "atom_id"}:
        new["eval_type"] = "fill_blank"
        new["scoring_method"] = "fill_blank_exact_match"
        return new
    fields = schema_fields(new.get("schema") or {})
    if len(fields) <= 1:
        new["eval_type"] = "fill_blank"
        new["scoring_method"] = "fill_blank_exact_match"
        return new
    new["eval_type"] = "fill_table"
    new["scoring_method"] = "fill_table_field_accuracy"
    return new


def main():
    global PKG, PAYLOAD, SCORING, REPORTS
    parser = argparse.ArgumentParser()
    parser.add_argument("--package-root", type=Path, required=True)
    args = parser.parse_args()
    PKG = args.package_root
    PAYLOAD = PKG / "data/chem_core_mixed_payload.jsonl"
    SCORING = PKG / "scoring/chem_core_mixed_scoring_metadata.json"
    REPORTS = PKG / "reports"

    REPORTS.mkdir(parents=True, exist_ok=True)
    payload = load_jsonl(PAYLOAD)
    scoring = json.loads(SCORING.read_text(encoding="utf-8"))
    meta_by_id = {row["sample_id"]: row for row in scoring}
    converted_payload = [convert_payload(row, meta_by_id[row["sample_id"]]) for row in payload]
    converted_scoring = [convert_meta(row) for row in scoring]

    write_jsonl(PAYLOAD, converted_payload)
    SCORING.write_text(json.dumps(converted_scoring, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    by_type = defaultdict(list)
    by_score_type = defaultdict(list)
    for row in converted_payload:
        by_type[row["eval_type"]].append(row)
    for row in converted_scoring:
        by_score_type[row["eval_type"]].append(row)
    for name, rows in by_type.items():
        write_jsonl(PKG / f"data/by_type/{name}_payload.jsonl", rows)
    for name, rows in by_score_type.items():
        (PKG / f"scoring/{name}_scoring.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    summary = {
        "package_name": "chem_core_mixed_autoscore_v1_2_choice_fillblank",
        "source_package": "chem_core_mixed_autoscore_v1_1",
        "total": len(converted_payload),
        "eval_type_counts": dict(Counter(row["eval_type"] for row in converted_payload)),
        "original_eval_type_counts": dict(Counter((row.get("source_trace") or {}).get("v1_2_original_eval_type", row["eval_type"]) for row in converted_payload)),
        "read_only_source": True,
        "api_called": False,
        "model_run": False,
    }
    (REPORTS / "choice_fillblank_conversion_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    lines = ["# Choice + Fill-Blank Conversion Summary", ""]
    for key, value in summary.items():
        if isinstance(value, dict):
            lines.append(f"- {key}:")
            for subkey, subvalue in value.items():
                lines.append(f"  - {subkey}: {subvalue}")
        else:
            lines.append(f"- {key}: {value}")
    (REPORTS / "choice_fillblank_conversion_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
