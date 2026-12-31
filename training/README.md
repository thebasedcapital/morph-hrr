# MorphHRR Cloud GPU Distillation & HuggingFace Release Pipeline

Turnkey single-GPU distillation and HuggingFace Hub export pipeline that converts popular causal LLMs into **`<Model>-MorphHRR`** drop-in models in **15–45 minutes on a single L4 / A100 / RTX 4090**.

## Target Models & Embedding Savings

| Base Model | Vocab × `d_model` | BF16 Embed Size | MorphHRR Compressed (`K=8192`) | Compression |
| --- | --- | --- | --- | --- |
| `Qwen/Qwen3-0.6B` | `151,936 × 1,024` | `311 MB` (**25%+ of model!**) | `~42 MB` | **~7.4×** |
| `Qwen/Qwen2.5-0.5B-Instruct` | `151,936 × 896` | `272 MB` | `~36 MB` | **~7.5×** |
| `HuggingFaceTB/SmolLM2-360M-Instruct` | `49,152 × 960` | `94 MB` | `~32 MB` | **~3.0×** |
| `HuggingFaceTB/SmolLM2-1.7B-Instruct` | `49,152 × 2,048` | `201 MB` | `~58 MB` | **~3.5×** |
| `meta-llama/Llama-3.2-1B-Instruct` | `128,256 × 2,048` | `525 MB` | `~72 MB` | **~7.3×** |

## Pipeline Overview

1. **`training/train_hf_morph_hrr.py`**:
   - **Step 1**: Fits `PretrainedEmbeddingBridge` (`dim=2048, mode=osc`) on the teacher's full embedding matrix, keeping exact top-K frequent rows (`--keep_top_k 8192`), initializing a Residual SwiGLU MLP + `CliffordTorusEmbedding` affix residual + **per-row norm-matching scales** (solving the tied `lm_head` norm-shift problem).
   - **Step 2**: Freezes the teacher backbone and distills with **Forward KL Divergence** on clean text/code passages + **30% batch Typo/OOV Healing Consistency Loss** + random-tail embedding anchor regularization + optional `r=16` LoRA (`q_proj`, `v_proj`, `o_proj`).
   - **Step 3**: Saves `checkpoint.pt`, `morph_hrr_bridge.npz`, `morph_config.json`, and an automated Before/After `eval_report.json` (compression ratio, naive vs norm-matched tied `lm_head` KL, clean PPL & Top-1 agreement, typo/OOV KL & recovery, and morphology probing).
2. **`training/export_hf_repo.py`**:
   - Packages the checkpoint into a HuggingFace Hub repository (`configuration_morph_hrr.py`, `modeling_morph_hrr.py`, `config.json`, `model.safetensors`, `morph_hrr_bridge.npz`, tokenizer files, and an auto-generated `README.md` Model Card) with optional `--push_to_hub`.
3. **`training/gcp_launch.sh`**:
   - One-command GCP Compute Engine (`gcloud compute instances create`) launcher for **L4 (`g2-standard-8`, ~$0.80/hr)** or **A100 (`a2-highgpu-1g`)** with automatic repo clone, Rust SIMD build, training, export, and `--auto-stop` poweroff.

## Local Dry-Run Verification (No Downloads)

Verify the entire training + export pipeline locally in seconds on a synthetic Transformer:

```bash
PYTHONPATH=src python3 training/train_hf_morph_hrr.py --dry_run --output_dir /tmp/morph_hrr_ckpt
PYTHONPATH=src python3 training/export_hf_repo.py --dry_run --checkpoint_dir /tmp/morph_hrr_ckpt --out_dir /tmp/morph_hrr_hf
```

## Option A: GCP Compute Engine One-Command Launch

```bash
chmod +x training/gcp_launch.sh

# L4 GPU (~$0.80/hr, ~$0.50 per run, auto-stops VM when done)
./training/gcp_launch.sh \
  --model_id Qwen/Qwen3-0.6B \
  --gpu l4 \
  --keep_top_k 8192 \
  --steps 600 \
  --push_to_hub thebasedcapital/Qwen3-0.6B-MorphHRR \
  --hf_token "$HF_TOKEN"

# Spot L4 (~$0.30/hr) with GCS backup:
./training/gcp_launch.sh \
  --model_id Qwen/Qwen3-0.6B \
  --gpu l4 \
  --spot \
  --gcs_bucket gs://my-morph-hrr-artifacts
```

## Option B: Runpod 1-Liner (`runpodctl`)

Launch a single RTX 4090 / L4 / A100 pod directly with `runpodctl` (already installed):

```bash
runpodctl create pod \
  --name morph-hrr-qwen3 \
  --gpuType "NVIDIA GeForce RTX 4090" \
  --gpuCount 1 \
  --imageName "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04" \
  --containerDiskSize 50 \
  --env "HF_TOKEN=$HF_TOKEN" \
  --args "bash -lc 'git clone --depth 1 https://github.com/thebasedcapital/morph-hrr.git /workspace/morph-hrr && cd /workspace/morph-hrr && pip install -q transformers accelerate safetensors huggingface_hub datasets && PYTHONPATH=src python3 training/train_hf_morph_hrr.py --model_id Qwen/Qwen3-0.6B --output_dir /workspace/ckpt && PYTHONPATH=src python3 training/export_hf_repo.py --checkpoint_dir /workspace/ckpt --out_dir /workspace/hf_export --push_to_hub thebasedcapital/Qwen3-0.6B-MorphHRR && runpodctl stop pod \$RUNPOD_POD_ID'"
```

## Using the Exported HuggingFace Model

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "thebasedcapital/Qwen3-0.6B-MorphHRR"
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_id, torch_dtype=torch.bfloat16, trust_remote_code=True
).cuda()

inputs = tokenizer("The engineer disconnected the malfunctioning sensor and", return_tensors="pt").to("cuda")
out = model.generate(**inputs, max_new_tokens=32)
print(tokenizer.decode(out[0], skip_special_tokens=True))
```
