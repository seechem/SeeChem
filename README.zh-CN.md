<h1 align="center"><sub>SeeChem · 视觉语言模型三维化学推理诊断基准</sub></h1>

<p align="center"><a href="README.md">English</a> · <strong>简体中文</strong></p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.14655"><img alt="Paper · arXiv" src="https://img.shields.io/badge/Paper-arXiv-4259a8"></a>
  <a href="https://huggingface.co/datasets/AI4Chem-Research/SeeChem"><img alt="Dataset · Hugging Face" src="https://img.shields.io/badge/Dataset-Hugging%20Face-926000"></a>
  <a href="#快速开始"><img alt="Evaluation · Python" src="https://img.shields.io/badge/Evaluation-Python-16755f"></a>
</p>

<p align="center">
  <a href="assets/seechem-overview.pdf"><img src="assets/seechem-overview.svg" width="900" alt="Figure 2. SeeChem benchmark composition, three diagnostic stages, and scalable data generation"></a>
</p>

<p align="center"><a href="assets/seechem-overview.pdf">📐 图 2 · 矢量 PDF</a></p>

<p align="center">
  <a href="https://seechem.github.io/">🌐 项目主页</a> ·
  <a href="https://arxiv.org/abs/2612.14655">📖 论文（arXiv）</a> ·
  <a href="https://huggingface.co/datasets/AI4Chem-Research/SeeChem">🤗 数据集</a> ·
  <a href="https://github.com/seechem/SeeChem/releases/tag/evaluation-data">📦 评测包</a>
</p>
## 目录

- [关于 SeeChem](#关于-seechem)
- [数据集与示例](#数据集与示例)
- [快速开始](#快速开始)
- [评测](#评测)
- [结果](#结果)
- [引用](#引用)
- [仓库结构与许可](#仓库结构与许可)

## 关于 SeeChem

SeeChem 是面向视觉语言模型的诊断基准。它以渲染后的三维分子结构为输入，分三个阶段考查空间关系识别、化学规则应用及两者的综合推理。论文已被 **AAAI 2027 主技术赛道**录用。

## 数据集与示例

Hugging Face 提供 `stage1`、`stage2` 和 `stage3` 的 Parquet 测试集。需登录具备仓库访问权限的账号。[Hugging Face 数据集](https://huggingface.co/datasets/AI4Chem-Research/SeeChem)

```python
from datasets import load_dataset

dataset = load_dataset("AI4Chem-Research/SeeChem", "stage1", split="test")
```

评测包包含 `eval.jsonl`、`scoring.json`、**380 张 PNG 图片**及校验清单。**5,421 道题**覆盖 CIP 优先级、Re/Si 面、E2 反式共平面几何、Bürgi–Dunitz 进攻几何和扭转偏好。将压缩包解压至 `data/`，即可给已有预测打分。[下载评测包](https://github.com/seechem/SeeChem/releases/download/evaluation-data/seechem-evaluation.zip)

```sh
python3 evaluation/quickstart.py --predictions predictions.jsonl --scoring data/scoring.json --out-dir scores
```

评测包保留冻结的题面与评分目标，图片使用可移植路径。发布审计记录了 **17 处题面与输出 schema 不一致**。仓库自带少量题目、原图和示例预测供检查。[示例](examples/smoke/)

## 快速开始

在刚克隆的仓库中，使用 **Python 3.10 或更新版本**运行自检。

```sh
python3 evaluation/quickstart.py
```

自检会检查附带图片，并对三条示例预测打分。预期结果为 **2 条正确、2 条可解析、1 次推理失败**。失败调用按整题答错、正确字段数为零处理。自检无需下载模型或提供 API 密钥。

## 评测

### 本地模型

使用支持 CUDA 的 PyTorch 环境，并安装 Pillow、Transformers 和 Accelerate。下面的 smoke 命令对每种任务与阶段组合运行一题。

```bash
python evaluation/inference/run_vlm_seechem_eval.py \
  --payload data/eval.jsonl \
  --model /path/to/your/checkpoint \
  --output outputs/smoke/predictions.jsonl \
  --state outputs/smoke/state.json \
  --mode smoke --per-group 1 --max-new-tokens 512 --seed 20260716
```

### 给预测打分

将预测 JSONL 和相应题目的评分元数据交给评分器。

```bash
python evaluation/scoring/score_mixed_outputs.py \
  --outputs outputs/smoke/predictions.jsonl \
  --scoring data/scoring.json \
  --out-dir outputs/smoke/scoring
```

评分元数据决定评测范围。跑 smoke 时请用只包含该批样本 ID 的评分文件。使用全量评分文件时，未提交预测的题目会计为缺失。全量推理使用 `--mode full` 和新的输出目录。

### 通过 API 评测

API 运行器使用 Python 标准库，支持有视觉能力、兼容 OpenAI `/chat/completions` 的服务。原始题面和按顺序排列的图片会一起发送。使用无需鉴权的本地回环服务时可省略密钥。

```bash
export OPENAI_BASE_URL='https://your-provider.example/v1'
# Set OPENAI_API_KEY in your shell or secret manager before running.
python evaluation/inference/run_api_seechem_eval.py \
  --payload data/eval.jsonl \
  --model your-provider-model-id \
  --output outputs/api-smoke/predictions.jsonl \
  --mode smoke --per-group 1
```

服务要求时使用 `--token-limit-field max_completion_tokens`，且仅在服务支持时传入 `--temperature`。更换端点、模型、题目或解码设置时，请使用新的输出文件。以相同命令重跑会跳过成功记录并重试失败记录。全量评测使用 `--mode full`，再用上面的评分命令处理预测。复现历史 API 分数需要原服务部署和请求设置。

## 结果

以下为 [arXiv v1 表 2](https://arxiv.org/pdf/2612.14655v1#page=6) 中的部分模型结果。总体严格准确率以全部 5,421 道题为分母，只有输出符合格式要求且所有必填字段均与参考答案一致，才计为答对。

| 模型 | 总体严格准确率 |
| --- | ---: |
| GPT-5.5 | 38.59% |
| Qwen3-VL-32B | 25.60% |
| InternVL3.5-14B | 22.52% |

[历史回放](https://github.com/seechem/SeeChem/blob/83af010d0da72d5c826d3ed848321ebe777db47c/README.zh-CN.md#%E7%BB%93%E6%9E%9C)单独保留，不作为论文报告的成绩。快速开始中的自检仅用示例预测检验评分流程。

## 引用

下方 BibTeX 附有论文中的共同贡献说明。

```bibtex
@misc{li2026seechemdiagnosticbenchmark3d,
      title={SeeChem: A Diagnostic Benchmark for 3D Chemical Reasoning in Vision-Language Models},
      author={Mingxian Li and Kun Xiang and Xiao Dong and Haoyuan Li and Zhen-Hua Zhao and Jingbin Tan and Terry Jingchen Zhang and Haiyang Hu and Yangle Fang and Kunkun Liu and Changzheng Zhang and Dandan Tu and Xiaodan Liang},
      year={2026},
      eprint={2612.14655},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.14655},
      note={Mingxian Li, Kun Xiang, and Xiao Dong contributed equally.},
}
```

## 仓库结构与许可

- [`evaluation/`](evaluation/) 包含评分器和外部模型评测工具。
- [`examples/smoke/`](examples/smoke/) 包含少量题目、图片和示例输出。
- [`data/build/`](data/build/) 包含数据准备脚本。

历史构建脚本可用 `--help` 查看参数，部分脚本接受 `--source-root` 或 `--package-root`。请在工作副本中执行会更新文件的迁移脚本。

源代码、基准题目、图片和标注采用 **Apache License 2.0**。[许可证](LICENSE)
