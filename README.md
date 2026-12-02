# SeeChem: A Diagnostic Benchmark for 3D Chemical Reasoning in Vision-Language Models

This paper has been accepted to the **AAAI 2027 Main Technical Track**. This repository provides the
evaluation tools for the **AAAI v1.2** benchmark.

## Quick start

From a fresh checkout, run this with Python 3.10 or later:

```sh
python3 evaluation/quickstart.py
```

The command checks the bundled images, scores illustrative predictions for three
real benchmark questions, and compares the scores with the expected values.
It should report **2 correct, 2 parseable, and 1 inference failure**. The failed call
counts as an incorrect question and contributes zero correct fields.
No model download or API key is needed for this check.

![An atom-labeled molecule from the CIP-priority task](examples/smoke/images/cip_chain/cip_chain_parent_000001__canonical.png)

## Download the evaluation data

[SeeChem on Hugging Face](https://huggingface.co/datasets/AI4Chem-Research/SeeChem)
provides the `stage1`, `stage2`, and `stage3` test splits as Parquet files.

```python
from datasets import load_dataset

dataset = load_dataset("AI4Chem-Research/SeeChem", "stage1", split="test")
```


[Download the AAAI v1.2 evaluation archive](https://github.com/AI4Chem-Research/SeeChem/releases/download/aaai-v1.2-eval/seechem-aaai-v1.2-eval.zip).
It contains `eval.jsonl`, `scoring.json`, **380 PNGs**, and a checksum
manifest. It covers **5,421 questions** spanning CIP priority, Re/Si face,
E2 anti-periplanar geometry, Bürgi–Dunitz approach, and torsion preference.
Unzip it into `data/`. For existing model predictions, run:

```sh
python3 evaluation/quickstart.py --predictions predictions.jsonl --scoring data/scoring.json --out-dir scores
```

The downloadable archive preserves the frozen prompts and scoring targets,
uses portable image paths, and omits internal provenance. Historical QA
records include known issues, including 17 prompt/schema mismatches flagged by
a release audit. Treat this as the historical v1.2 evaluation snapshot.

## Historical results

Whole-question strict accuracy on the 5,421-question AAAI v1.2 replay was
36.06% for GPT-5.5, 35.29% for Qwen3-VL-32B, and 29.55% for InternVL3.5-14B.
These are historical replay results. The bundled quick start checks the
software against illustrative predictions.

## Citation

*SeeChem: A Diagnostic Benchmark for 3D Chemical Reasoning in Vision-Language
Models.* Accepted to the AAAI Conference on Artificial Intelligence, 2027.
Camera-ready author metadata and the proceedings link will be added when finalized.

## Run model inference

Run these commands from the repository root. Use Python with PyTorch, Pillow,
and Transformers installed for GPU inference. The scorer uses the Python
standard library. The example filenames below stand for your own local copies
of the SeeChem v1.2 evaluation payload, scoring metadata, and model checkpoint.

```text
data/
├── eval.jsonl
├── scoring.json
└── images/
models/
└── checkpoint/
```

Use relative image references such as `images/example.png` in the payload's
`image_paths` field. The runner resolves them relative to the JSONL file.
Keep the payload's sample IDs aligned with the scoring metadata. If your
archived payload still contains source-machine paths, use the release image
path map to rewrite only `image_paths` in a runtime copy. Keep the archived
JSONL and its checksums with the release.

## Repository layout

- `evaluation/inference/` contains the local CUDA and API runners.
- `evaluation/scoring/` scores prediction JSONL from either runner.
- `data/build/` contains historical package build and migration scripts.
- `training/` contains the post-SFT evaluation driver.

## Model downloads

These checkpoints match the model or variant names in the archived AAAI v1.2
runs. The exact historical Hub commit is unavailable for some checkpoints.
Models with a native adapter or a model-specific decoding protocol require that
adapter or protocol to reproduce the historical score.

- [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)
- [Qwen3-VL-32B-Instruct-FP8](https://huggingface.co/Qwen/Qwen3-VL-32B-Instruct-FP8)
- [Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B)
- [InternVL3.5-14B](https://huggingface.co/OpenGVLab/InternVL3_5-14B)
- [SmolVLM2-2.2B-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct)
- [ChemVLM-8B](https://huggingface.co/AI4Chem/ChemVLM-8B)
- [ChemVLM-26B-1-2](https://huggingface.co/AI4Chem/ChemVLM-26B-1-2)
- [ChemDFM-X-v1.0-13B](https://huggingface.co/OpenDFM/ChemDFM-X-v1.0-13B)
- [ChemVLR-7B](https://huggingface.co/xxxllz/ChemVLR-7B)
- [RxnIM / ReactionImgLLM-7B](https://huggingface.co/datasets/CYF200127/RxnIM/blob/main/RxnIM-7b.zip)
  (the authors distribute the checkpoints from a dataset repository)
- [TinyChemVL-4B](https://modelscope.cn/models/Noct25/TinyChemVL)
  (the authors distribute weights on ModelScope)
- OpenAI API (hosted baseline)

The post-SFT comparison uses [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)
as its base. Supply your own trained checkpoint for the SFT side of the
comparison.

For example, install the Hugging Face CLI and download the 8B checkpoint:

```bash
python -m pip install huggingface_hub
hf download Qwen/Qwen3-VL-8B-Instruct --local-dir models/checkpoint
```

## Run local evaluation

Activate a CUDA-enabled PyTorch environment with Pillow, Transformers and Accelerate. Start with one example per task and layer:

```bash
python evaluation/inference/run_vlm_seechem_eval.py \
  --payload data/eval.jsonl \
  --model models/checkpoint \
  --output outputs/smoke/predictions.jsonl \
  --state outputs/smoke/state.json \
  --mode smoke --per-group 1 --max-new-tokens 512 --seed 20260716
```

## Score predictions

Use the JSONL produced by either runner as `--outputs`. For the local smoke
run above, use:

```bash
python evaluation/scoring/score_mixed_outputs.py \
  --outputs outputs/smoke/predictions.jsonl \
  --scoring data/scoring.json \
  --out-dir outputs/smoke/scoring
```

The scorer uses the metadata file as its evaluation set. For smoke metrics,
use metadata restricted to the smoke sample IDs. With full metadata it will
count questions without predictions as missing. For full evaluation, run
inference with `--mode full` and a fresh output directory, then score against
the full metadata file.

## Run evaluation through an API

The API runner uses Python's standard library and accepts a vision-capable
OpenAI-compatible `/chat/completions` endpoint. It sends the original prompt
and ordered images as data URLs. Set your provider's base URL and export your
key in your shell. An unauthenticated local endpoint on loopback can omit the key.

```bash
export OPENAI_BASE_URL='https://your-provider.example/v1'
# Set OPENAI_API_KEY in your shell or secret manager before running.
python evaluation/inference/run_api_seechem_eval.py \
  --payload data/eval.jsonl \
  --model your-provider-model-id \
  --output outputs/api-smoke/predictions.jsonl \
  --mode smoke --per-group 1
```

Use `--token-limit-field max_completion_tokens` if required by your
provider. Pass `--temperature` only if the endpoint supports it. Use a new
output file when changing the endpoint, model, payload or decoding settings.
Rerunning the same command skips successful records and retries failed ones.
Use `--mode full` to evaluate all records. Pass the API predictions JSONL to
the same scoring command shown above. This interface provides a way to evaluate
hosted models. Recreating historical API scores requires the original
provider deployment and request settings.

## Optional scripts

Historical build scripts in `data/build/` accept `--source-root` or `--package-root`. Run
`--help` on the script for its options. Run package migrations on a working
copy because they update package files.

To run the Linux post-SFT comparison, provide both local checkpoints, the
training log, and the evaluation inputs. The script also uses Bash, jq, and
GNU coreutils.

```bash
TRAIN_RUN=models/sft-checkpoint \
TRAIN_LOG=outputs/training.log \
BASE_MODEL=models/base-checkpoint \
EVAL_ROOT=outputs/comparison \
PAYLOAD=data/eval.jsonl \
SCORING=data/scoring.json \
bash training/run_seechem_v1_2_after_sft.sh
```

The SFT comparison driver expects an existing checkpoint. The fine-tuning
configuration, training data package, and tuned checkpoint are pending separate
release.

Local model inference runs offline. Prediction and log files may contain paths
from the machine that generated them.

## License

SeeChem source code is available under the [Apache License 2.0](LICENSE).
The SeeChem AAAI v1.2 benchmark questions, images, and annotations are also
licensed under Apache-2.0. Linked model weights retain their upstream licenses.
