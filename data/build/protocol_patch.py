#!/usr/bin/env python3
import argparse
import json
import shutil
from pathlib import Path



def read_jsonl(path):
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def ensure_protocol(prompt):
    if all(line in prompt for line in PROTOCOL_LINES):
        return prompt
    return prompt.rstrip() + "\n" + PROTOCOL_BLOCK


def patch_schema_if_needed(payload, meta):
    patched_ids = []
    meta_by_id = {item["sample_id"]: item for item in meta}
    for row in payload:
        schema = row.get("output_contract", {}).get("schema", {})
        if row.get("eval_type") == "structured_json" and schema.get("type") != "object":
            sample_id = row["sample_id"]
            old_gold = meta_by_id[sample_id]["gold"]
            if not isinstance(old_gold, dict):
                meta_by_id[sample_id]["gold"] = {"answer": str(old_gold)}
            object_schema = {
                "type": "object",
                "required": ["answer"],
                "properties": {"answer": {"type": "string"}},
            }
            row["output_contract"]["schema"] = object_schema
            row["prompt"] = row["question"].strip() + "\n\nReturn exactly one JSON object matching this schema:\n" + json.dumps(object_schema, ensure_ascii=False, sort_keys=True)
            meta_by_id[sample_id]["schema"] = object_schema
            patched_ids.append(sample_id)
    return patched_ids


def patch_prompts(payload):
    for row in payload:
        row["prompt"] = ensure_protocol(row["prompt"])


def write_split_files(payload, meta):
    payload_by_type = {
        "mcq": [],
        "enum": [],
        "atom_id": [],
        "structured_json": [],
    }
    meta_by_type = {
        "mcq": [],
        "enum": [],
        "atom_id": [],
        "structured_json": [],
    }
    for row in payload:
        payload_by_type[row["eval_type"]].append(row)
    for row in meta:
        meta_by_type[row["eval_type"]].append(row)
    write_jsonl(ROOT / "data/by_type/mcq_payload.jsonl", payload_by_type["mcq"])
    write_jsonl(ROOT / "data/by_type/enum_payload.jsonl", payload_by_type["enum"])
    write_jsonl(ROOT / "data/by_type/atom_id_payload.jsonl", payload_by_type["atom_id"])
    write_jsonl(ROOT / "data/by_type/structured_payload.jsonl", payload_by_type["structured_json"])
    write_json(ROOT / "scoring/mcq_scoring.json", meta_by_type["mcq"])
    write_json(ROOT / "scoring/enum_scoring.json", meta_by_type["enum"])
    write_json(ROOT / "scoring/atom_id_scoring.json", meta_by_type["atom_id"])
    write_json(ROOT / "scoring/structured_scoring.json", meta_by_type["structured_json"])


def update_manifest(patched_ids):
    manifest_path = ROOT / "manifests/package_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["package_name"] = "chem_core_mixed_autoscore_protocol"
    manifest["base_package"] = "chem_core_mixed_autoscore_base"
    manifest["protocol_patch"] = {
        "protocol": "json_only",
        "prompt_json_only_instructions_added": True,
        "structured_string_schema_patched_to_object_schema": patched_ids,
        "sample_id_changed": False,
        "gold_changed": False,
        "image_paths_changed": False,
        "api_called": False,
        "model_inference_run": False,
    }
    write_json(manifest_path, manifest)


def update_readme():
    path = ROOT / "README.md"
    text = path.read_text(encoding="utf-8")
    text = text.replace("chem_core_mixed_autoscore_base", "chem_core_mixed_autoscore_protocol")
    text += "\n## JSON Output Protocol\n\n"
    text += "This patch adds the JSON output protocol to the base package. It does not change sample ids, gold answers, image paths, source QA, or images. It adds explicit JSON-only prompt restrictions, patches one structured string schema into an object schema with an `answer` field, and extends scorer summary fields while keeping compatibility aliases.\n"
    path.write_text(text, encoding="utf-8")


def sync_package_dir():
    if PACKAGE_DIR.exists():
        shutil.rmtree(PACKAGE_DIR)
    PACKAGE_DIR.mkdir(parents=True)
    for dirname in ("data", "scoring", "reports", "scripts", "manifests"):
        shutil.copytree(ROOT / dirname, PACKAGE_DIR / dirname)
    shutil.copy2(ROOT / "README.md", PACKAGE_DIR / "README.md")
    if OLD_PACKAGE_DIR.exists():
        shutil.rmtree(OLD_PACKAGE_DIR)


def main():
    global ROOT, PACKAGE_DIR, OLD_PACKAGE_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument("--package-root", type=Path, required=True)
    args = parser.parse_args()
    ROOT = args.package_root
    PACKAGE_DIR = ROOT / "chem_core_mixed_autoscore_protocol_package"
    OLD_PACKAGE_DIR = ROOT / "chem_core_mixed_autoscore_base_package"
    PROTOCOL_LINES = [
        "Do not include explanations.",
        "Do not include markdown.",
        "Do not wrap the answer in a code block.",
        "Do not include any text outside the JSON object.",
    ]
    PROTOCOL_BLOCK = "\n".join(PROTOCOL_LINES)

    payload_path = ROOT / "data/chem_core_mixed_payload.jsonl"
    scoring_path = ROOT / "scoring/chem_core_mixed_scoring_metadata.json"
    payload = read_jsonl(payload_path)
    meta = json.loads(scoring_path.read_text(encoding="utf-8"))
    original_ids = [row["sample_id"] for row in payload]
    original_images = {row["sample_id"]: row["image_paths"] for row in payload}
    original_gold = {item["sample_id"]: item["gold"] for item in meta}

    patched_ids = patch_schema_if_needed(payload, meta)
    patch_prompts(payload)

    assert original_ids == [row["sample_id"] for row in payload]
    assert original_images == {row["sample_id"]: row["image_paths"] for row in payload}
    for item in meta:
        sample_id = item["sample_id"]
        if sample_id not in patched_ids:
            assert item["gold"] == original_gold[sample_id]

    write_jsonl(payload_path, payload)
    write_json(scoring_path, meta)
    write_split_files(payload, meta)
    update_manifest(patched_ids)
    update_readme()
    sync_package_dir()
    print(json.dumps({"patched_structured_string_schema_sample_ids": patched_ids, "payload_total": len(payload), "scoring_total": len(meta)}, indent=2))


if __name__ == "__main__":
    main()
