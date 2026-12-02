#!/usr/bin/env python3
"""Run SeeChem through a vision-capable OpenAI-compatible Chat Completions API."""

import argparse
import base64
import json
import mimetypes
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from run_vlm_seechem_eval import completed_ids, resolve_image, rows, select_records


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def message_content(record, payload):
    content = []
    for name in record.get("image_paths") or []:
        image = resolve_image(name, payload)
        mime, _ = mimetypes.guess_type(image.name)
        if not mime or not mime.startswith("image/"):
            raise ValueError("unsupported image type")
        encoded = base64.b64encode(image.read_bytes()).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}})
    content.append({"type": "text", "text": record["prompt"]})
    return content


def complete(opener, endpoint, headers, body, timeout):
    request = Request(endpoint, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
    with opener.open(request, timeout=timeout) as response:
        result = json.load(response)
    answer = result["choices"][0]["message"]["content"]
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("empty or non-text response")
    return answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--per-group", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--token-limit-field", choices=("max_tokens", "max_completion_tokens"), default="max_tokens")
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--timeout", type=float, default=120)
    args = parser.parse_args()
    if args.per_group < 1 or args.max_tokens < 1 or args.timeout <= 0:
        parser.error("per-group, max-tokens, and timeout must be positive")

    base = os.environ.get("OPENAI_BASE_URL", "").rstrip("/")
    address = urlsplit(base)
    local = address.hostname in {"localhost", "127.0.0.1", "::1"}
    if not address.hostname or address.username or address.password or address.query or address.fragment:
        parser.error("set OPENAI_BASE_URL to the API base URL, for example an HTTPS URL ending in /v1")
    if address.scheme != "https" and not (address.scheme == "http" and local):
        parser.error("use HTTPS for hosted APIs")
    endpoint = base + "/chat/completions"
    key = os.environ.get("OPENAI_API_KEY")
    if not key and not local:
        parser.error("set OPENAI_API_KEY for the hosted API")
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    opener = build_opener(NoRedirect())

    records = select_records(list(rows(args.payload)), args.mode, args.per_group)
    if args.output.is_file() and any(row.get("model") != args.model for row in rows(args.output)):
        parser.error("use a fresh output file for a different model")
    done = completed_ids(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    errors = 0
    with args.output.open("a", encoding="utf-8") as output:
        for record in records:
            sample_id = str(record["sample_id"])
            if sample_id in done:
                continue
            result = {key: record.get(key) for key in ("eval_type", "task", "layer")}
            result.update(sample_id=sample_id, model=args.model, raw_response=None, inference_error=None)
            try:
                content = message_content(record, args.payload)
                body = {"model": args.model, "messages": [{"role": "user", "content": content}],
                        args.token_limit_field: args.max_tokens}
                if args.temperature is not None:
                    body["temperature"] = args.temperature
                result["raw_response"] = complete(opener, endpoint, headers, body, args.timeout)
            except HTTPError as error:
                result["inference_error"] = f"HTTP {error.code}"
                error.close()
            except (URLError, OSError, ValueError, KeyError, IndexError, TypeError) as error:
                result["inference_error"] = type(error).__name__
            output.write(json.dumps(result, ensure_ascii=False) + "\n")
            output.flush()
            if result["inference_error"]:
                errors += 1
                print(f"{sample_id}: {result['inference_error']}", flush=True)
                if result["inference_error"] in {"HTTP 401", "HTTP 403", "HTTP 429"}:
                    break
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
