<h1 align="center">SeeChem</h1>
<p align="center"><strong>A Diagnostic Benchmark for 3D Chemical Reasoning in Vision-Language Models</strong></p>

<p align="center">
  <a href="https://seechem.github.io/assets/seechem-paper.pdf"><img alt="Paper · AAAI 2027" src="https://img.shields.io/badge/Paper-AAAI%202027-4259a8"></a>
  <a href="https://huggingface.co/datasets/AI4Chem-Research/SeeChem"><img alt="Dataset · Hugging Face" src="https://img.shields.io/badge/Dataset-Hugging%20Face-926000"></a>
  <a href="#quick-start"><img alt="Evaluation · Python" src="https://img.shields.io/badge/Evaluation-Python-16755f"></a>
</p>

<p align="center">
  <a href="https://seechem.github.io/"><img src="https://seechem.github.io/assets/molecule.png" width="300" alt="Annotated molecular conformer from SeeChem"></a>
</p>

<p align="center">
  <a href="https://seechem.github.io/">Project page</a> ·
  <a href="https://seechem.github.io/assets/seechem-paper.pdf">Paper</a> ·
  <a href="https://huggingface.co/datasets/AI4Chem-Research/SeeChem">Dataset</a> ·
  <a href="https://github.com/seechem/SeeChem/releases/tag/evaluation-data">Evaluation archive</a>
</p>

## Contents

- [About SeeChem](#about-seechem)
- [Dataset and examples](#dataset-and-examples)
- [Quick start](#quick-start)
- [Evaluation](#evaluation)
- [Results](#results)
- [Citation](#citation)
- [Repository layout and license](#repository-layout-and-license)

## About SeeChem

SeeChem is a diagnostic benchmark for vision-based reasoning over rendered 3D molecular structures. Its three stages test spatial-relation identification, chemical-rule application, and the integration of both. The paper was accepted to the **AAAI 2027 Main Technical Track**.

<p align="center">
  <a href="https://seechem.github.io/assets/benchmark.png"><img src="https://seechem.github.io/assets/benchmark.png" width="760" alt="SeeChem benchmark composition, stages, and data construction"></a>
</p>

## Dataset and examples

[SeeChem on Hugging Face](https://huggingface.co/datasets/AI4Chem-Research/SeeChem)
provides the `stage1`, `stage2`, and `stage3` test splits as Parquet files.

```python
from datasets import load_dataset

dataset = load_dataset("AI4Chem-Research/SeeChem", "stage1", split="test")
```


[Download the SeeChem evaluation archive](https://github.com/seechem/SeeChem/releases/download/evaluation-data/seechem-evaluation.zip).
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
a release audit. Treat this as the historical evaluation snapshot.

The [bundled examples](examples/smoke/) include benchmark questions, rendered images, and illustrative predictions. The Hugging Face dataset and GitHub release require repository access.

## Quick start

From a fresh checkout, run the bundled check with Python 3.10 or later.

```sh
python3 evaluation/quickstart.py
```

The command checks the bundled images, scores illustrative predictions for three
real benchmark questions, and compares the scores with the expected values.
It should report **2 correct, 2 parseable, and 1 inference failure**. The failed call
counts as an incorrect question and contributes zero correct fields.
No model download or API key is needed for this check.

## Evaluation

### Local evaluation with an external model

To evaluate your own model locally, use a CUDA-enabled PyTorch environment
with Pillow, Transformers, and Accelerate. Pass the path to your external
checkpoint. The example runs one question per task and layer.

```bash
python evaluation/inference/run_vlm_seechem_eval.py \
  --payload data/eval.jsonl \
  --model /path/to/your/checkpoint \
  --output outputs/smoke/predictions.jsonl \
  --state outputs/smoke/state.json \
  --mode smoke --per-group 1 --max-new-tokens 512 --seed 20260716
```

### Score predictions

Pass a prediction JSONL and the scoring metadata file for the questions you
want to evaluate.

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

### Run evaluation through an API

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

## Results

Whole-question strict accuracy on the 5,421-question SeeChem replay was
36.06% for GPT-5.5, 35.29% for Qwen3-VL-32B, and 29.55% for InternVL3.5-14B.
These are historical replay results. The bundled quick start checks the
software against illustrative predictions.

See the [camera-ready paper](https://seechem.github.io/assets/seechem-paper.pdf) for the full experiments and stage-wise analysis.

## Citation

```bibtex
@inproceedings{li2027seechem,
  title = {{SeeChem}: A Diagnostic Benchmark for {3D} Chemical
           Reasoning in Vision-Language Models},
  author = {Li, Mingxian and Xiang, Kun and Dong, Xiao and Li, Haoyuan
            and Zhao, Zhen-Hua and Tan, Jingbin and Zhang, Terry Jingchen
            and Hu, Haiyang and Fang, Yangle and Liu, Kunkun
            and Zhang, Changzheng and Tu, Dandan and Liang, Xiaodan},
  booktitle = {AAAI Conference on Artificial Intelligence},
  year = {2027}
}
```

## Repository layout and license

- `evaluation/` contains the scorer and optional runners for evaluating external models.
- `examples/smoke/` contains a small set of benchmark questions, images, and example outputs.
- `data/build/` contains dataset preparation scripts.

### Build scripts

Historical build scripts in `data/build/` accept `--source-root` or `--package-root`. Run
`--help` on the script for its options. Run package migrations on a working
copy because they update package files.

### License

SeeChem source code is available under the [Apache License 2.0](LICENSE).
The SeeChem benchmark questions, images, and annotations are also
licensed under Apache-2.0.
