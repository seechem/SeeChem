#!/usr/bin/env python3
"""Resumable offline VLM inference with visual-ablation controls."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from vlm_device_map import resolve_device_configuration


def rows(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_image(path: str, payload: Path) -> Path:
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = payload.parent / candidate
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(path)


def completed_ids(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    return {str(row["sample_id"]) for row in rows(path) if row.get("sample_id") and not row.get("inference_error")}


def select_records(records: list[dict[str, Any]], mode: str, per_group: int) -> list[dict[str, Any]]:
    if mode == "full":
        return records
    selected: list[dict[str, Any]] = []
    counts: dict[tuple[str, str], int] = {}
    for record in records:
        key = (str(record.get("task")), str(record.get("layer")))
        if counts.get(key, 0) >= per_group:
            continue
        selected.append(record)
        counts[key] = counts.get(key, 0) + 1
    return selected


def shuffled_images(records: list[dict[str, Any]], seed: int) -> dict[str, list[str]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[(str(record.get("task")), str(record.get("layer")))].append(record)
    mapping: dict[str, list[str]] = {}
    for key, group in sorted(groups.items()):
        ordered = sorted(group, key=lambda row: str(row["sample_id"]))
        images = [list(row.get("image_paths") or []) for row in ordered]
        local = random.Random(f"{seed}:{key[0]}:{key[1]}")
        shift = local.randrange(1, len(images)) if len(images) > 1 else 0
        rotated = images[shift:] + images[:shift]
        for record, paths in zip(ordered, rotated):
            mapping[str(record["sample_id"])] = paths
    return mapping


def write_state(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def render_chat_template(processor: Any, messages: list[dict[str, Any]], disable_thinking: bool) -> str:
    template_kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": True,
    }
    if disable_thinking:
        template_kwargs["enable_thinking"] = False
    return processor.apply_chat_template(messages, **template_kwargs)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--mode", choices=("smoke", "full"), default="full")
    parser.add_argument("--per-group", type=int, default=1)
    parser.add_argument("--visual-control", choices=("normal", "question_only", "shuffled"), default="normal")
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--device-map", choices=("single", "auto", "qwen3vl32b-2gpu"), default="single")
    parser.add_argument("--max-memory", type=str, default=None)
    parser.add_argument("--seed", type=int, default=20260814)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    args = parser.parse_args()

    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        raise ValueError("invalid shard parameters")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    visible_device_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    device_map, max_memory, input_device = resolve_device_configuration(
        args.device_map, visible_device_count, args.max_memory
    )

    payload_records = list(rows(args.payload))
    control_images = shuffled_images(payload_records, args.seed) if args.visual_control == "shuffled" else {}
    selected_records = select_records(payload_records, args.mode, args.per_group)
    records = [record for index, record in enumerate(selected_records) if index % args.shard_count == args.shard_index]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.state.parent.mkdir(parents=True, exist_ok=True)
    done = completed_ids(args.output)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, torch_dtype=dtype, device_map=device_map, max_memory=max_memory,
        trust_remote_code=True, local_files_only=True, low_cpu_mem_usage=True,
    ).eval()
    started = datetime.now().astimezone().isoformat(timespec="seconds")
    print(json.dumps({
        "event": "model_loaded", "model": str(args.model), "visual_control": args.visual_control,
        "dtype": str(dtype), "gpu": torch.cuda.get_device_name(0), "payload_sha256": sha256(args.payload),
        "planned": len(records), "already_completed": len(done), "shard_count": args.shard_count,
        "shard_index": args.shard_index, "device_map": args.device_map, "max_memory": max_memory,
    }, ensure_ascii=False), flush=True)
    completed = len(done & {str(record["sample_id"]) for record in records})
    errors = 0
    for record in records:
        sample_id = str(record["sample_id"])
        if sample_id in done:
            continue
        started_item = time.perf_counter()
        opened: list[Image.Image] = []
        source_paths = [] if args.visual_control == "question_only" else (
            control_images[sample_id] if args.visual_control == "shuffled" else list(record.get("image_paths") or [])
        )
        try:
            resolved = [resolve_image(path, args.payload) for path in source_paths]
            opened = [Image.open(path).convert("RGB") for path in resolved]
            content = [{"type": "image", "image": image} for image in opened]
            content.append({"type": "text", "text": record["prompt"]})
            messages = [{"role": "user", "content": content}]
            chat_text = render_chat_template(processor, messages, args.disable_thinking)
            processor_args: dict[str, Any] = {"text": [chat_text], "return_tensors": "pt"}
            if opened:
                processor_args["images"] = opened
            inputs = processor(**processor_args)
            inputs = {key: value.to(input_device) if hasattr(value, "to") else value for key, value in inputs.items()}
            with torch.inference_mode():
                generated = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False, use_cache=True)
            prompt_length = inputs["input_ids"].shape[-1]
            raw = processor.batch_decode(generated[:, prompt_length:], skip_special_tokens=True)[0].strip()
            result = {
                "sample_id": sample_id, "eval_type": record.get("eval_type"), "task": record.get("task"),
                "layer": record.get("layer"), "model": str(args.model), "raw_response": raw,
                "visual_control": args.visual_control, "image_paths": [str(path) for path in resolved],
                "latency_s": time.perf_counter() - started_item, "inference_error": None,
                "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            }
            completed += 1
        except Exception as error:
            errors += 1
            result = {
                "sample_id": sample_id, "eval_type": record.get("eval_type"), "task": record.get("task"),
                "layer": record.get("layer"), "model": str(args.model), "raw_response": None,
                "visual_control": args.visual_control, "image_paths": source_paths,
                "latency_s": time.perf_counter() - started_item, "inference_error": repr(error),
                "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            }
        finally:
            for image in opened:
                image.close()
        with args.output.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(result, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
        state = {
            "schema_version": "seechem-v1.3-calibration-inference-state-2", "status": "running",
            "started_at": started, "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "mode": args.mode, "visual_control": args.visual_control, "planned": len(records),
            "completed_without_error": completed, "errors_this_run": errors, "last_sample_id": sample_id,
            "output": str(args.output), "job_allocation": os.environ.get("SLURM_JOB_ID", "unknown"),
            "physical_gpu_index": os.environ.get("CUDA_VISIBLE_DEVICES", "unknown"),
            "shard_count": args.shard_count, "shard_index": args.shard_index,
        }
        write_state(args.state, state)
        print(json.dumps({"event": "processed", **state}, ensure_ascii=False), flush=True)
    final = json.loads(args.state.read_text(encoding="utf-8")) if args.state.is_file() else {}
    final.update({"status": "completed", "completed_at": datetime.now().astimezone().isoformat(timespec="seconds")})
    write_state(args.state, final)


if __name__ == "__main__":
    main()
