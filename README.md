# MARC: Memory-Augmented RL Token Compression for Efficient Video Understanding

[![Paper](https://img.shields.io/badge/Paper-ICLR%202026-blue)](https://arxiv.org/pdf/2510.07915)
[![Paper](https://img.shields.io/badge/HF_Model-orange)](https://huggingface.co/collections/Memories-ai/marc)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

Official implementation of **MARC** (Memory-Augmented RL Token Compression), accepted at ICLR 2026.

## Overview

MARC is a novel framework for efficient video understanding that combines:
- **Visual Memory Retriever (VMR)**: Segments videos into event-level fragments and retrieves query-relevant clips
- **Compression Group Relative Policy Optimization (C-GRPO)**: An RL-based distillation strategy that compresses video tokens while preserving reasoning ability

# ✅ To-Do List

## 🧭 Project 
- [ ] Training code release
- [ ] Inference code release
- [ ] Model release
- [ ] VMR code release



### Key Results

- **95% reduction** in visual tokens (64 frames → 1 frame equivalent)
- **72% reduction** in GPU memory usage
- **23.9% reduction** in generation latency
- **Nearly identical performance** to 64-frame baseline (42.20 vs 42.21 mean accuracy)

## Installation

### Prerequisites

- Python >= 3.8
- CUDA >= 11.8
- PyTorch >= 2.0

### Step 1: Install base dependencies

```bash
bash setup.sh
```

This will install:
- The MARC package from `src/marc`
- Core dependencies (transformers, wandb, tensorboard, etc.)
- Flash Attention 2
- vLLM for efficient inference
- Additional utilities (nltk, rouge_score, deepspeed)

### Step 2: Replace Transformers source files

After installing transformers, you need to replace two files in your transformers installation with the modified versions that enable compression:

```bash
# Find your transformers installation directory
python -c "import transformers; print(transformers.__file__)"

# Copy the modified files
# Replace <TRANSFORMERS_PATH>/models/qwen2_5_vl/modeling_qwen2_5_vl.py with qwen2_5_vl/modeling_qwen2_5_vl(compress).py
# Replace <TRANSFORMERS_PATH>/models/qwen2_5_vl/processing_qwen2_5_vl.py with qwen2_5_vl/processing_qwen2_5_vl(compress).py
```

## Quick Start

### Inference Example

```python
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
import torch

# Load model
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    "path/to/model",
    torch_dtype=torch.bfloat16,
    device_map="auto"
)
processor = AutoProcessor.from_pretrained("path/to/model")

# Prepare video input
messages = [{
    "role": "user",
    "content": [
        {"type": "video", "video": "path/to/video.mp4"},
        {"type": "text", "text": "What is happening in this video?"}
    ]
}]

# Generate with compression
inputs = processor(
    messages=messages,
    videos=videos,
    compress=True,  # Enable compression
    return_tensors="pt"
).to("cuda")

outputs = model.generate(**inputs, compress=True, max_new_tokens=512)
response = processor.decode(outputs[0], skip_special_tokens=True)
```

See [inference_script/inference_example.py](inference_script/inference_example.py) for a complete example.

## Training

### C-GRPO Training

```bash
python training_script/grpo.py \
    --model_name_or_path Qwen/Qwen2.5-VL-3B-Instruct \
    --dataset_name path/to/training_data.json \
    --output_dir ./outputs/marc-grpo \
    --num_train_epochs 3 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --learning_rate 1e-6 \
    --max_pixels 12845056 \
    --min_pixels 3136
```

### Supervised Fine-Tuning (SFT)

For comparison with standard SFT:

```bash
python training_script/sft_video.py \
    --model_name_or_path Qwen/Qwen2.5-VL-3B-Instruct \
    --dataset_name path/to/training_data.json \
    --output_dir ./outputs/marc-sft \
    --num_train_epochs 3 \
    --per_device_train_batch_size 1 \
    --learning_rate 1e-6
```

## Evaluation

### Benchmark Evaluation

To evaluate on the six benchmarks (VSI-Bench, VideoMMMU, MMVU, MVBench, TempCompass, VideoMME):

```bash
python inference_script/eval_bench.py \
    --model_path path/to/trained/model \
    --file_name experiment_name
```

Results will be saved to `src/marc/eval_results/`.

### Visual Memory Retriever (VMR)

To use VMR for preprocessing videos:

```bash
python inference_script/eval_bench_VMR.py \
    --model_path path/to/model \
    --file_name experiment_name
```

This reconstructs benchmark videos using the top-k most relevant clips and saves them alongside the original videos.

## Project Structure

```
MARC/
├── qwen2_5_vl/                      # Modified Qwen2.5-VL model files
│   ├── modeling_qwen2_5_vl(compress).py   # Model with compression support
│   └── processing_qwen2_5_vl(compress).py # Processor with compression support
├── trainer/                         # Training implementations
│   ├── grpo_trainer.py             # C-GRPO trainer
│   └── vllm_grpo_trainer_modified.py      # vLLM-based trainer
├── training_script/                 # Training entry points
│   ├── grpo.py                     # C-GRPO training script
│   └── sft_video.py                # SFT training script
├── inference_script/                # Inference and evaluation
│   ├── inference_example.py        # Simple inference example
│   ├── eval_bench.py               # Benchmark evaluation
│   └── eval_bench_VMR.py           # Evaluation with VMR
├── src/                            # Utilities and dependencies
│   ├── marc/                       # MARC base package
│   ├── qwen-vl-utils/              # Qwen VL utilities
│   └── utlis/                      # Additional utilities
├── VMR/                            # Visual Memory Retriever module
├── archive/                        # Archived experiments
├── setup.sh                        # Installation script
└── README.md                       # This file
```

## Benchmarks

MARC was evaluated on six video understanding benchmarks:

| Benchmark | Task Type | Avg. Duration | # Samples |
|-----------|-----------|---------------|-----------|
| VSI-Bench | Video reasoning | ~180s | 4,342 |
| VideoMMMU | Video reasoning | ~506s | 766 |
| MMVU | Video reasoning | ~90s | 539 |
| MVBench | Video understanding | ~30s | 3,367 |
| TempCompass | Temporal reasoning | ~20s | 6,330 |
| VideoMME | Long video understanding | ~500s-2400s | 2,268 |

## Results

### Performance Comparison

| Method | VSI | VideoMMMU | MMVU | MVBench | TempCompass | VideoMME | Mean |
|--------|-----|-----------|------|---------|-------------|----------|------|
| Qwen2.5-VL-3B (64f) | 32.93 | 35.33 | 48.64 | 44.77 | 38.05 | 53.55 | 42.21 |
| MARC-3B (1f) | **27.55** | **33.11** | **51.99** | **45.82** | **55.34** | 39.44 | **42.20** |

### Efficiency Improvements

- **Visual Tokens**: 2589.93 → 122.69 (95% reduction)
- **GPU Memory**: 41.6 GB → 11.5 GB (72% reduction)
- **Generation Latency**: 0.46s → 0.35s (23.9% reduction)

## Training Data

We use a subset of the Video-R1-260K dataset:
- **5K samples** for C-GRPO training
- Includes both video and image data
- Covers multiple domains: Knowledge, Math, Chart, Spatial, OCR, General reasoning
- See [training data distribution](MARC_Memory_Augmented_RL_.pdf) in the paper

## Citation

If you find MARC useful for your research, please cite:

```bibtex
@inproceedings{marc2026,
  title={MARC: Memory-Augmented RL Token Compression for Efficient Video Understanding},
  author={Anonymous},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2026}
}
```

## Acknowledgments

This project builds upon:
- [Video-R1](https://github.com/tulerfeng/Video-R1) for the base training framework
- [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL) for the base vision-language model
- [TRL](https://github.com/huggingface/trl) for the GRPO implementation

## License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.

## Contact

For questions and feedback, please open an issue on GitHub.
