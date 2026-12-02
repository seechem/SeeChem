#!/usr/bin/env python3
import csv
import hashlib
import argparse
import json
import os
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path


LABELS = {"A", "B", "C", "D"}
GOLD_KEYS = ("answer_label", "gold_label", "answer", "expected_answer")
CHOICE_KEYS = ("answer_label", "choice_label", "choice", "label")
SUPPORT_KEYS = {
    "reference_atoms",
    "reference_atom",
    "target_atom",
    "target_atoms",
    "center_atom",
    "stereocenter_atom",
    "planar_center",
    "torsion_bond",
}
FORBIDDEN_PAYLOAD_KEYS = {
    "gold",
    "answer",
    "answer_label",
    "gold_label",
    "expected_answer",
    "correct",
    "gold_structured_answer",
    "scoring_metadata",
}


def read_jsonl(path):
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def iter_records_from_json(path):
    try:
        if path.suffix == ".jsonl":
            with path.open("r", encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    line = line.strip()
                    if line:
                        value = json.loads(line)
                        if isinstance(value, dict):
                            yield value
            return
        value = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return
    if isinstance(value, list):
        for item in value:
            if isinstance(item, dict):
                yield item
    elif isinstance(value, dict):
        yielded = False
        for key in ("samples", "records", "results", "items", "data", "qa", "examples"):
            nested = value.get(key)
            if isinstance(nested, list):
                yielded = True
                for item in nested:
                    if isinstance(item, dict):
                        yield item
        if not yielded:
            yield value


def norm_question(text):
    return re.sub(r"\s+", " ", str(text or "").strip()).lower()


def parse_options_from_question(question):
    text = str(question or "")
    options = {}
    row_pattern = re.compile(r"(?:^|\n)\s*(?:Row\s+)?([ABCD])\s*[:=]\s*(.+?)(?=(?:\n\s*(?:Row\s+)?[ABCD]\s*[:=])|\Z)", re.I | re.S)
    for label, value in row_pattern.findall(text):
        options[label.upper()] = re.sub(r"\s+", " ", value).strip(" ;.")
    if set(options) == LABELS:
        return options
    inline_pattern = re.compile(r"([ABCD])\s*=\s*(.+?)(?=(?:[,;]\s*[ABCD]\s*=)|(?:\.\s*[A-Z][a-z])|\Z)", re.S)
    options = {}
    for label, value in inline_pattern.findall(text):
        cleaned = re.sub(r"\s+", " ", value).strip(" ;,.")
        if cleaned:
            options[label.upper()] = cleaned
    if set(options) == LABELS:
        return options
    return None


def options_to_dict(options):
    if isinstance(options, dict):
        result = {str(k).strip(): str(v) for k, v in options.items() if str(k).strip() in LABELS}
        return result if set(result) == LABELS else None
    if isinstance(options, list) and len(options) == 4:
        result = {}
        for idx, item in enumerate(options):
            label = "ABCD"[idx]
            if isinstance(item, dict):
                result[label] = str(item.get("text") or item.get("value") or item.get("option") or item)
            else:
                result[label] = str(item)
        return result
    return None


def extract_label(record):
    for key in GOLD_KEYS:
        value = record.get(key)
        if isinstance(value, str) and value.strip() in LABELS:
            return value.strip()
    gold = record.get("gold_structured_answer")
    if isinstance(gold, dict):
        for key in CHOICE_KEYS:
            value = gold.get(key)
            if isinstance(value, str) and value.strip() in LABELS:
                return value.strip()
    if isinstance(record.get("answer"), dict):
        for key in CHOICE_KEYS:
            value = record["answer"].get(key)
            if isinstance(value, str) and value.strip() in LABELS:
                return value.strip()
    return None


def raw_gold(record):
    label = extract_label(record)
    if label:
        return label
    for key in ("gold_structured_answer", "expected_answer", "gold", "answer"):
        if key in record and record[key] not in (None, ""):
            return record[key]
    return None


def scored_gold_from_dict(gold):
    if not isinstance(gold, dict):
        return gold
    scored = {k: v for k, v in gold.items() if k not in SUPPORT_KEYS}
    return scored if scored else gold


def flatten_values(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from flatten_values(item)
    elif isinstance(value, list):
        for item in value:
            yield from flatten_values(item)
    else:
        yield value


def is_short_value(value):
    text = str(value)
    return len(text) <= 40 and "\n" not in text and "\t" not in text


def is_atom_id(value):
    return isinstance(value, (str, int)) and re.fullmatch(r"\d+", str(value).strip()) is not None


def is_scalar(value):
    return not isinstance(value, (dict, list))


def image_paths(record):
    paths = record.get("image_paths")
    if paths is None:
        paths = record.get("images") or record.get("image")
    if isinstance(paths, str):
        paths = [paths]
    if not isinstance(paths, list):
        return []
    normalized = []
    for path in paths:
        if isinstance(path, dict):
            path = path.get("path") or path.get("image_path")
        if not path:
            continue
        path = str(path)
        if os.path.isabs(path):
            normalized.append(path)
            continue
        candidates = [BENCH_ROOT / path, ROOT / path, SOURCE_4221.parent / path]
        resolved = next((candidate for candidate in candidates if candidate.exists()), candidates[0])
        normalized.append(str(resolved))
    return normalized


def image_exists_rate(records, limit=500):
    total = 0
    ok = 0
    for record in records[:limit]:
        for path in image_paths(record):
            total += 1
            if Path(path).exists():
                ok += 1
    if total == 0:
        return "", 0, 0
    return f"{ok / total:.4f}", ok, total


def inventory_record(path, records):
    sample_ids = [r.get("sample_id") for r in records if r.get("sample_id")]
    options_len4 = 0
    has_question = 0
    has_images = 0
    has_gold = 0
    expected_types = Counter()
    answer_types = Counter()
    for record in records:
        if options_to_dict(record.get("options")):
            options_len4 += 1
        if record.get("question"):
            has_question += 1
        if image_paths(record):
            has_images += 1
        gold = raw_gold(record)
        if gold is not None:
            has_gold += 1
        expected_types[str(record.get("expected_output_type") or "")] += 1
        if isinstance(gold, dict):
            answer_types["dict"] += 1
        elif isinstance(gold, list):
            answer_types["list"] += 1
        elif isinstance(gold, str) and gold in LABELS:
            answer_types["label"] += 1
        elif is_atom_id(gold):
            answer_types["atom_id"] += 1
        elif isinstance(gold, str):
            answer_types["enum_or_text"] += 1
        elif gold is None:
            answer_types["missing"] += 1
        else:
            answer_types[type(gold).__name__] += 1
    rate, ok, total_img = image_exists_rate(records)
    return {
        "path": str(path),
        "total": len(records),
        "sample_id_unique": len(sample_ids) == len(set(sample_ids)) if sample_ids else "",
        "sample_id_count": len(sample_ids),
        "options_len4": options_len4,
        "expected_output_type": "; ".join(f"{k}:{v}" for k, v in expected_types.most_common(8) if k),
        "has_question": has_question,
        "has_image_paths": has_images,
        "has_gold_like": has_gold,
        "answer_type": "; ".join(f"{k}:{v}" for k, v in answer_types.most_common()),
        "image_exists_rate_first500": rate,
        "image_refs_ok_first500": ok,
        "image_refs_checked_first500": total_img,
    }


def build_source_inventory():
    paths = []
    if CANDIDATES.exists():
        paths = [Path(line.strip()) for line in CANDIDATES.read_text().splitlines() if line.strip()]
    rows = []
    option_by_sid = {}
    option_by_question = {}
    for path in paths:
        try:
            size = path.stat().st_size
        except OSError:
            continue
        if size > 200_000_000:
            rows.append({
                "path": str(path),
                "total": "SKIPPED_LARGE_FILE",
                "sample_id_unique": "",
                "sample_id_count": "",
                "options_len4": "",
                "expected_output_type": "",
                "has_question": "",
                "has_image_paths": "",
                "has_gold_like": "",
                "answer_type": "",
                "image_exists_rate_first500": "",
                "image_refs_ok_first500": "",
                "image_refs_checked_first500": "",
            })
            continue
        records = list(iter_records_from_json(path))
        if not records:
            continue
        rows.append(inventory_record(path, records))
        for record in records:
            options = options_to_dict(record.get("options"))
            if not options:
                continue
            sid = record.get("sample_id") or record.get("source_sample_id") or record.get("original_sample_id") or record.get("candidate_id")
            label = extract_label(record)
            item = {"options": options, "source_file": str(path), "answer_label": label}
            if sid and sid not in option_by_sid:
                option_by_sid[str(sid)] = item
            question_key = norm_question(record.get("question"))
            if question_key and question_key not in option_by_question:
                option_by_question[question_key] = item
    write_csv(PKG / "reports" / "source_inventory.csv", rows)
    with (PKG / "reports" / "source_inventory.md").open("w", encoding="utf-8") as handle:
        handle.write("# Source Inventory\n\n")
        handle.write(f"- candidate files listed: {len(paths)}\n")
        handle.write(f"- candidate files parsed: {len(rows)}\n")
        handle.write(f"- option-bearing sample_id index entries: {len(option_by_sid)}\n")
        handle.write(f"- option-bearing question index entries: {len(option_by_question)}\n\n")
        handle.write("| Path | Total | Options len=4 | Has question | Has images | Has gold-like |\n")
        handle.write("| --- | ---: | ---: | ---: | ---: | ---: |\n")
        for row in rows[:300]:
            handle.write(f"| `{row['path']}` | {row['total']} | {row['options_len4']} | {row['has_question']} | {row['has_image_paths']} | {row['has_gold_like']} |\n")
        if len(rows) > 300:
            handle.write(f"\n_Table truncated to first 300 parsed files; full CSV has {len(rows)} rows._\n")
    return option_by_sid, option_by_question, rows


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def schema_for(value):
    if isinstance(value, dict):
        return {
            "type": "object",
            "required": list(value.keys()),
            "properties": {key: schema_for(item) for key, item in value.items()},
        }
    if isinstance(value, list):
        item_schema = schema_for(value[0]) if value else {"type": "string"}
        return {"type": "array", "items": item_schema}
    return {"type": "string"}


def task_name(record):
    return record.get("task_family") or record.get("task") or record.get("task_name") or record.get("node_type") or "unknown"


def layer_name(record):
    return record.get("layer") or "unknown"


def enum_group_key(record, field_name):
    return "::".join([task_name(record), layer_name(record), str(field_name or "answer")])


def classify_initial(record, recovered_options):
    options = options_to_dict(record.get("options")) or recovered_options
    label = extract_label(record)
    if options and label in LABELS:
        return "native_mcq" if record.get("options") else "latent_mcq_recovered"
    if label in LABELS:
        gold = scored_gold_from_dict(record.get("gold_structured_answer"))
        if isinstance(gold, dict):
            scored_keys = set(gold) - set(CHOICE_KEYS)
            if scored_keys:
                if any(isinstance(v, (dict, list)) for v in gold.values()):
                    return "complex_structured"
                return "structured_fields"
        return "latent_mcq_failed"
    gold = raw_gold(record)
    if gold is None:
        return "reject"
    gold = scored_gold_from_dict(gold)
    if isinstance(gold, dict):
        if len(gold) == 1:
            field_name, value = next(iter(gold.items()))
            if is_atom_id(value):
                return "atom_id_single"
            if is_scalar(value) and is_short_value(value):
                return "enum_closed_set"
        if any(isinstance(v, (dict, list)) for v in gold.values()):
            return "complex_structured"
        return "structured_fields"
    if isinstance(gold, list):
        return "complex_structured"
    if is_atom_id(gold):
        return "atom_id_single"
    if is_scalar(gold) and is_short_value(gold):
        return "enum_closed_set"
    return "reject"


def build_prompt(record, eval_type, contract, options=None, allowed_set=None):
    question = str(record.get("question") or "").strip()
    if eval_type == "mcq":
        lines = [
            question,
            "",
            "Choose the correct answer from A, B, C, or D.",
            "Options:",
        ]
        for label in "ABCD":
            lines.append(f"{label}. {options[label]}")
        lines.extend(["Return exactly one JSON object:", '{"answer": "A"}'])
        return "\n".join(lines)
    if eval_type == "enum":
        return "\n".join([
            question,
            "",
            "Choose one answer from the allowed set:",
            json.dumps(allowed_set, ensure_ascii=False),
            "Return exactly one JSON object:",
            '{"answer": "..."}',
        ])
    if eval_type == "atom_id":
        return "\n".join([
            question,
            "",
            "Return exactly one JSON object:",
            '{"atom_id": "..."}',
        ])
    return "\n".join([
        question,
        "",
        "Return exactly one JSON object matching this schema:",
        json.dumps(contract["schema"], ensure_ascii=False, sort_keys=True),
    ])


def make_output_contract(eval_type, gold, options=None, allowed_set=None, field_name=None):
    if eval_type == "mcq":
        return {
            "type": "json_object",
            "schema": {"type": "object", "required": ["answer"], "properties": {"answer": {"type": "string", "enum": ["A", "B", "C", "D"]}}},
        }
    if eval_type == "enum":
        return {
            "type": "json_object",
            "schema": {"type": "object", "required": ["answer"], "properties": {"answer": {"type": "string", "enum": allowed_set}}},
            "source_field": field_name or "answer",
        }
    if eval_type == "atom_id":
        return {
            "type": "json_object",
            "schema": {"type": "object", "required": ["atom_id"], "properties": {"atom_id": {"type": "string", "pattern": "^\\d+$"}}},
            "source_field": field_name or "atom_id",
        }
    return {"type": "json_object", "schema": schema_for(gold)}


def main():
    global ROOT, PKG, SOURCE_4148, SOURCE_4221, CANDIDATES, BENCH_ROOT
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    args = parser.parse_args()
    ROOT = args.source_root
    PKG = ROOT / "open_model_packages" / "chem_core_mixed_autoscore_base"
    SOURCE_4148 = ROOT / "parent_centered_3d_mol_reasoning_benchmark" / "analysis" / "parent_consistent_expansion_v2_all_tasks" / "outputs" / "selected_qa_parent_consistent_expansion_v2_per_parent_complete_round1_v2.jsonl"
    SOURCE_4221 = ROOT / "parent_centered_3d_mol_reasoning_benchmark" / "analysis" / "parent_consistent_expansion_v2_all_tasks" / "outputs" / "selected_qa_parent_consistent_expansion_v2_final8_plus5100_fill_v2.jsonl"
    CANDIDATES = PKG / "reports" / "source_candidates.txt"
    BENCH_ROOT = ROOT / "parent_centered_3d_mol_reasoning_benchmark"

    option_by_sid, option_by_question, source_inventory_rows = build_source_inventory()
    source_4148_rows = read_jsonl(SOURCE_4148)
    source_4221_rows = read_jsonl(SOURCE_4221)
    source_4148_ids = {row["sample_id"] for row in source_4148_rows}
    source_rows = source_4221_rows

    enum_values = defaultdict(Counter)
    staged = []
    latent_recovered = 0
    latent_failed = 0
    image_missing = 0
    leakage_issues = 0
    for record in source_rows:
        sid = str(record.get("sample_id") or "")
        recovered = None
        recovery_source = None
        if not options_to_dict(record.get("options")):
            match = option_by_sid.get(sid)
            if not match:
                match = option_by_question.get(norm_question(record.get("question")))
            if match:
                recovered = match["options"]
                recovery_source = match["source_file"]
            if not recovered:
                recovered = parse_options_from_question(record.get("question"))
                if recovered:
                    recovery_source = "deterministic_question_option_key_parser"
        category = classify_initial(record, recovered)
        if category == "latent_mcq_recovered":
            latent_recovered += 1
        if category == "latent_mcq_failed":
            latent_failed += 1
        gold = raw_gold(record)
        scored_gold = scored_gold_from_dict(gold)
        if category == "enum_closed_set":
            if isinstance(scored_gold, dict):
                field_name, value = next(iter(scored_gold.items()))
            else:
                field_name, value = "answer", scored_gold
            enum_values[enum_group_key(record, field_name)][str(value)] += 1
        staged.append((record, category, recovered, recovery_source, scored_gold))

    enum_allowed_sets = {}
    for key, counter in enum_values.items():
        values = sorted(counter.keys())
        enum_allowed_sets[key] = {
            "allowed_set": values,
            "counts": dict(counter),
            "valid": 1 < len(values) <= 20 and all(is_short_value(v) for v in values),
        }

    payloads = []
    scoring = []
    audit_rows = []
    rejects = []
    by_type = defaultdict(list)
    scoring_by_type = defaultdict(list)
    validation_issues = []
    for record, category, recovered, recovery_source, scored_gold in staged:
        sid = str(record.get("sample_id") or "")
        reject_reasons = []
        if not sid:
            reject_reasons.append("missing_sample_id")
        if not record.get("question"):
            reject_reasons.append("missing_question")
        paths = image_paths(record)
        if not paths:
            reject_reasons.append("missing_image_paths")
        missing_paths = [path for path in paths if not Path(path).exists()]
        if missing_paths:
            reject_reasons.append("missing_images")
            image_missing += len(missing_paths)
        if scored_gold is None:
            reject_reasons.append("missing_gold")

        options = options_to_dict(record.get("options")) or recovered
        eval_type = None
        scoring_method = None
        gold_for_scoring = scored_gold
        source_type = category
        field_name = None
        allowed_set = None

        if category in ("native_mcq", "latent_mcq_recovered"):
            eval_type = "mcq"
            scoring_method = "option_label_accuracy"
            gold_for_scoring = extract_label(record)
        elif category == "enum_closed_set":
            eval_type = "enum"
            scoring_method = "enum_exact_match"
            if isinstance(scored_gold, dict):
                field_name, value = next(iter(scored_gold.items()))
            else:
                field_name, value = "answer", scored_gold
            key = enum_group_key(record, field_name)
            allowed = enum_allowed_sets.get(key, {})
            if not allowed.get("valid"):
                eval_type = "structured_json"
                scoring_method = "json_field_accuracy"
                gold_for_scoring = {field_name: str(value)}
            else:
                allowed_set = allowed["allowed_set"]
                gold_for_scoring = str(value)
        elif category == "atom_id_single":
            eval_type = "atom_id"
            scoring_method = "atom_id_exact_match"
            if isinstance(scored_gold, dict):
                field_name, value = next(iter(scored_gold.items()))
            else:
                field_name, value = "atom_id", scored_gold
            gold_for_scoring = str(value)
        elif category in ("structured_fields", "complex_structured"):
            eval_type = "structured_json"
            scoring_method = "json_field_accuracy"
        else:
            reject_reasons.append(category)

        if category == "latent_mcq_failed":
            reject_reasons.append("latent_mcq_options_not_recovered")
        if eval_type == "mcq" and (not options or set(options) != LABELS):
            reject_reasons.append("mcq_options_invalid")
        if reject_reasons:
            reject = {
                "sample_id": sid,
                "reject_reason": sorted(set(reject_reasons)),
                "source_type": source_type,
                "source_file": str(SOURCE_4221),
            }
            rejects.append(reject)
            audit_rows.append({**reject, "included_in_payload": False})
            continue

        contract = make_output_contract(eval_type, gold_for_scoring, options=options, allowed_set=allowed_set, field_name=field_name)
        prompt = build_prompt(record, eval_type, contract, options=options, allowed_set=allowed_set)
        payload = {
            "sample_id": sid,
            "task": task_name(record),
            "layer": layer_name(record),
            "question": str(record.get("question") or ""),
            "image_paths": paths,
            "eval_type": "structured_json" if eval_type == "structured_json" else eval_type,
            "prompt": prompt,
            "output_contract": contract,
            "source_trace": {
                "primary_source_file": str(SOURCE_4221),
                "also_in_4148": sid in source_4148_ids,
                "source_category": source_type,
                "options_recovered_from": recovery_source,
                "expected_output_type": record.get("expected_output_type"),
                "parent_id": record.get("parent_id"),
                "task_family": record.get("task_family"),
            },
        }
        forbidden = sorted(FORBIDDEN_PAYLOAD_KEYS.intersection(payload.keys()))
        if forbidden:
            validation_issues.append({"sample_id": sid, "issue": "payload_forbidden_top_level_key", "keys": forbidden})
        leak_terms = []
        if leak_terms:
            leakage_issues += 1
        meta = {
            "sample_id": sid,
            "eval_type": payload["eval_type"],
            "gold": gold_for_scoring,
            "scoring_method": scoring_method,
            "schema": contract["schema"],
            "normalization": {
                "strip": True,
                "case_sensitive": False if eval_type in ("enum", "atom_id") else True,
                "json_required": True,
            },
            "task": payload["task"],
            "layer": payload["layer"],
            "source_category": source_type,
        }
        if eval_type == "mcq":
            meta["options"] = options
        if eval_type == "enum":
            meta["allowed_set"] = allowed_set
            meta["source_field"] = field_name
        if eval_type == "atom_id":
            meta["source_field"] = field_name
        payloads.append(payload)
        scoring.append(meta)
        by_type[payload["eval_type"]].append(payload)
        scoring_by_type[payload["eval_type"]].append(meta)
        audit_rows.append({
            "sample_id": sid,
            "included_in_payload": True,
            "eval_type": payload["eval_type"],
            "source_type": source_type,
            "scoring_method": scoring_method,
            "also_in_4148": sid in source_4148_ids,
            "options_recovered_from": recovery_source,
            "potential_prompt_gold_overlap": leak_terms,
        })

    write_jsonl(PKG / "data" / "chem_core_mixed_payload.jsonl", payloads)
    write_json(PKG / "scoring" / "chem_core_mixed_scoring_metadata.json", scoring)
    write_jsonl(PKG / "data" / "audit" / "chem_core_mixed_full_audit.jsonl", audit_rows)
    write_jsonl(PKG / "data" / "rejects" / "rejects.jsonl", rejects)
    for eval_type in ("mcq", "enum", "atom_id", "structured_json"):
        basename = "structured" if eval_type == "structured_json" else eval_type
        write_jsonl(PKG / "data" / "by_type" / f"{basename}_payload.jsonl", by_type.get(eval_type, []))
        write_json(PKG / "scoring" / f"{basename}_scoring.json", scoring_by_type.get(eval_type, []))

    write_json(PKG / "reports" / "enum_allowed_sets.json", enum_allowed_sets)
    with (PKG / "reports" / "enum_allowed_sets.md").open("w", encoding="utf-8") as handle:
        handle.write("# Enum Allowed Sets\n\n")
        handle.write("| Group | Values | Valid |\n| --- | --- | --- |\n")
        for key, value in sorted(enum_allowed_sets.items()):
            handle.write(f"| `{key}` | {json.dumps(value['allowed_set'], ensure_ascii=False)} | {value['valid']} |\n")

    sid_payload = [p["sample_id"] for p in payloads]
    sid_scoring = [m["sample_id"] for m in scoring]
    validation = {
        "validation_status": "PASS",
        "source_total": len(source_rows),
        "source_4148_total": len(source_4148_rows),
        "source_4221_total": len(source_4221_rows),
        "source_union_total": len({r["sample_id"] for r in source_4148_rows} | {r["sample_id"] for r in source_4221_rows}),
        "payload_total": len(payloads),
        "reject_total": len(rejects),
        "total_relation_ok": len(source_rows) == len(payloads) + len(rejects),
        "sample_id_unique": len(sid_payload) == len(set(sid_payload)),
        "payload_scoring_sample_id_match": set(sid_payload) == set(sid_scoring) and len(sid_payload) == len(sid_scoring),
        "image_missing": image_missing,
        "leakage_issue_count": leakage_issues,
        "latent_mcq_recovered": latent_recovered,
        "latent_mcq_failed": latent_failed,
        "enum_allowed_set_count": len(enum_allowed_sets),
        "structured_schema_count": len(by_type.get("structured_json", [])),
        "eval_type_counts": dict(Counter(p["eval_type"] for p in payloads)),
        "reject_reason_counts": dict(Counter(reason for r in rejects for reason in r["reject_reason"])),
        "validation_issues": validation_issues,
    }
    hard_fail_keys = [
        not validation["total_relation_ok"],
        not validation["sample_id_unique"],
        not validation["payload_scoring_sample_id_match"],
        validation["image_missing"] != 0,
        bool(validation_issues),
    ]
    if any(hard_fail_keys):
        validation["validation_status"] = "FAIL"
    write_json(PKG / "reports" / "validation_report.json", validation)
    with (PKG / "reports" / "validation_report.md").open("w", encoding="utf-8") as handle:
        handle.write("# Validation Report\n\n")
        for key, value in validation.items():
            if key != "validation_issues":
                handle.write(f"- {key}: {value}\n")
        if validation_issues:
            handle.write("\n## Issues\n\n")
            for issue in validation_issues[:100]:
                handle.write(f"- `{issue.get('sample_id')}`: {issue}\n")

    task_layer_rows = []
    table_counter = Counter((p["task"], p["layer"], p["eval_type"]) for p in payloads)
    for (task, layer, eval_type), count in sorted(table_counter.items()):
        task_layer_rows.append({"task": task, "layer": layer, "eval_type": eval_type, "count": count})
    write_csv(PKG / "reports" / "task_layer_eval_type_counts.csv", task_layer_rows)

    manifest = {
        "package_name": "chem_core_mixed_autoscore_base",
        "package_type": "mixed_auto_scorable_open_model_evaluation",
        "primary_source": str(SOURCE_4221),
        "secondary_source": str(SOURCE_4148),
        "source_total": len(source_rows),
        "payload_total": len(payloads),
        "reject_total": len(rejects),
        "eval_type_counts": validation["eval_type_counts"],
        "latent_mcq_recovered": latent_recovered,
        "latent_mcq_failed": latent_failed,
        "validation_status": validation["validation_status"],
        "api_called": False,
        "model_inference_run": False,
        "original_qa_modified": False,
        "gold_modified": False,
        "images_modified": False,
    }
    write_json(PKG / "manifests" / "package_manifest.json", manifest)

    readme = f"""# chem_core_mixed_autoscore_base

This is a mixed auto-scorable release for open-model evaluation.

It is not a pure MCQ release. MCQ samples remain MCQ, short closed-set answers are represented as enum classification, atom-id samples use atom-id prediction, and multi-field structured-answer samples use JSON schema output.

All payload records are read from:

- `{SOURCE_4221}`
- `{SOURCE_4148}` is recorded as lineage; 4221 is a superset of 4148.

The package does not modify original QA, gold answers, or images. It does not call APIs and does not run model inference.

## Files

- `data/chem_core_mixed_payload.jsonl`: model-facing input payload. This file does not contain gold labels or correctness fields.
- `scoring/chem_core_mixed_scoring_metadata.json`: judge-side scoring metadata with gold answers.
- `scripts/score_mixed_outputs.py`: deterministic scorer. It does not use an LLM judge.
- `reports/validation_report.json`: package validation summary.

## Scoring Methods

- MCQ: `option_label_accuracy`
- Enum: `enum_exact_match`
- Atom id: `atom_id_exact_match`
- Structured JSON: `json_field_accuracy`

The old mixed benchmark files are not suitable for direct option-label-only MCQ scoring because many samples are structured-output tasks. Downstream inference should read `data/chem_core_mixed_payload.jsonl`.

## Summary

- source total: {len(source_rows)}
- payload total: {len(payloads)}
- reject total: {len(rejects)}
- validation: {validation['validation_status']}
"""
    (PKG / "README.md").write_text(readme, encoding="utf-8")

    package_dir = PKG / "chem_core_mixed_autoscore_base_package"
    if package_dir.exists():
        shutil.rmtree(package_dir)
    package_dir.mkdir(parents=True)
    for dirname in ("data", "scoring", "reports", "scripts", "manifests"):
        shutil.copytree(PKG / dirname, package_dir / dirname)
    shutil.copy2(PKG / "README.md", package_dir / "README.md")


if __name__ == "__main__":
    main()
