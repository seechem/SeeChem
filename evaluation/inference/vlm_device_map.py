"""Device-placement validation shared by SeeChem VLM runners."""

from __future__ import annotations


def resolve_device_configuration(
    mode: str, visible_device_count: int, max_memory_csv: str | None
) -> tuple[object, dict[int, str] | None, str]:
    """Return the safe Transformers placement contract for the allocation."""
    if visible_device_count < 1:
        raise RuntimeError("at least one allocated CUDA device required")
    if mode == "single":
        if visible_device_count != 1:
            raise RuntimeError(f"exactly one allocated CUDA device required, found {visible_device_count}")
        return {"": 0}, None, "cuda:0"
    if mode == "qwen3vl32b-2gpu":
        if visible_device_count != 2:
            raise RuntimeError(
                f"exactly two allocated CUDA devices required for qwen3vl32b-2gpu, found {visible_device_count}"
            )
        device_map: dict[str, int] = {
            "model.visual": 0,
            "model.language_model.embed_tokens": 0,
            "model.language_model.norm": 1,
            "lm_head": 1,
        }
        for layer_index in range(64):
            device_map[f"model.language_model.layers.{layer_index}"] = 0 if layer_index < 28 else 1
        return device_map, None, "cuda:0"
    if mode != "auto":
        raise ValueError(f"unsupported device-map mode: {mode}")
    if visible_device_count < 2:
        raise RuntimeError(f"at least two allocated CUDA devices required for auto placement, found {visible_device_count}")
    if max_memory_csv is None:
        return "auto", None, "cuda:0"
    limits = [limit.strip() for limit in max_memory_csv.split(",") if limit.strip()]
    if len(limits) != visible_device_count:
        raise ValueError("max-memory must provide one non-empty limit per visible CUDA device")
    return "auto", dict(enumerate(limits)), "cuda:0"
