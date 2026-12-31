#!/usr/bin/env bash
# Turnkey Google Cloud Platform (GCP) GPU launcher for MorphHRR distillation & HF export.
#
# Examples:
#   # L4 (~$0.80/hr, ~$0.50 total run) with auto-stop & push to HF Hub:
#   ./training/gcp_launch.sh \
#     --model_id Qwen/Qwen3-0.6B \
#     --gpu l4 \
#     --push_to_hub thebasedcapital/Qwen3-0.6B-MorphHRR \
#     --hf_token "$HF_TOKEN"
#
#   # A100 run for larger models (e.g., SmolLM2-1.7B-Instruct):
#   ./training/gcp_launch.sh --model_id HuggingFaceTB/SmolLM2-1.7B-Instruct --gpu a100 --steps 800
#
#   # Print the exact gcloud command & startup script without launching:
#   ./training/gcp_launch.sh --model_id Qwen/Qwen3-0.6B --gpu l4 --dry_run
set -euo pipefail

MODEL_ID="Qwen/Qwen3-0.6B"
GPU_TYPE="l4"
ZONE="us-central1-a"
PROJECT=""
INSTANCE_NAME="morph-hrr-distill-$(date +%m%d-%H%M)"
REPO_URL="https://github.com/thebasedcapital/morph-hrr.git"
BRANCH="main"
KEEP_TOP_K="8192"
HRR_DIM="2048"
STEPS="600"
BATCH_SIZE="2"
GRAD_ACCUM="4"
SEQ_LEN="256"
DATASET="wikitext"
PUSH_TO_HUB=""
HF_TOKEN="${HF_TOKEN:-}"
WANDB_API_KEY="${WANDB_API_KEY:-}"
WANDB_PROJECT=""
GCS_BUCKET=""
BOOT_DISK_GB="100"
SPOT="false"
AUTO_STOP="true"
DRY_RUN="false"

usage() {
  cat <<EOF
Usage: $0 [OPTIONS]
  --model_id ID        HuggingFace model ID (default: Qwen/Qwen3-0.6B)
  --gpu l4|a100|t4     GPU tier (default: l4 -> g2-standard-8, ~\$0.80/hr)
  --zone ZONE          GCP zone (default: us-central1-a)
  --project PROJECT    GCP project ID (defaults to active gcloud config)
  --instance_name NAME VM instance name
  --repo_url URL       Git repo URL (default: https://github.com/thebasedcapital/morph-hrr.git)
  --branch BRANCH      Git branch (default: main)
  --keep_top_k K       Exact head rows to preserve (default: 8192)
  --hrr_dim D          MorphHRR dimension (default: 2048)
  --steps N            Distillation steps (default: 600)
  --batch_size B       Micro-batch size (default: 2)
  --grad_accum G       Gradient accumulation steps (default: 4)
  --seq_len L          Sequence length (default: 256)
  --dataset NAME       Training dataset (default: wikitext)
  --push_to_hub REPO   HF Hub repo ID (e.g. thebasedcapital/Qwen3-0.6B-MorphHRR)
  --hf_token TOKEN     HuggingFace write token (or set HF_TOKEN env var)
  --wandb_project P    Optional Weights & Biases project
  --wandb_api_key K    Optional W&B API key (or set WANDB_API_KEY env var)
  --gcs_bucket BUCKET  Optional GCS bucket (gs://...) for checkpoint & log backup
  --spot               Use Spot VM pricing (~60-70% cheaper)
  --auto-stop          Power off VM automatically when finished/failed (default: ON)
  --no-auto-stop       Keep VM running after script exits
  --dry_run            Print generated gcloud command & startup script without launching
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model_id) MODEL_ID="$2"; shift 2 ;;
    --gpu) GPU_TYPE="$2"; shift 2 ;;
    --zone) ZONE="$2"; shift 2 ;;
    --project) PROJECT="$2"; shift 2 ;;
    --instance_name) INSTANCE_NAME="$2"; shift 2 ;;
    --repo_url) REPO_URL="$2"; shift 2 ;;
    --branch) BRANCH="$2"; shift 2 ;;
    --keep_top_k) KEEP_TOP_K="$2"; shift 2 ;;
    --hrr_dim) HRR_DIM="$2"; shift 2 ;;
    --steps) STEPS="$2"; shift 2 ;;
    --batch_size) BATCH_SIZE="$2"; shift 2 ;;
    --grad_accum) GRAD_ACCUM="$2"; shift 2 ;;
    --seq_len) SEQ_LEN="$2"; shift 2 ;;
    --dataset) DATASET="$2"; shift 2 ;;
    --push_to_hub) PUSH_TO_HUB="$2"; shift 2 ;;
    --hf_token) HF_TOKEN="$2"; shift 2 ;;
    --wandb_project) WANDB_PROJECT="$2"; shift 2 ;;
    --wandb_api_key) WANDB_API_KEY="$2"; shift 2 ;;
    --gcs_bucket) GCS_BUCKET="$2"; shift 2 ;;
    --spot) SPOT="true"; shift ;;
    --auto-stop) AUTO_STOP="true"; shift ;;
    --no-auto-stop) AUTO_STOP="false"; shift ;;
    --dry_run) DRY_RUN="true"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage; exit 1 ;;
  esac
done

case "$GPU_TYPE" in
  l4)
    MACHINE_TYPE="g2-standard-8"
    ACCEL="type=nvidia-l4,count=1"
    ;;
  a100)
    MACHINE_TYPE="a2-highgpu-1g"
    ACCEL="type=nvidia-a100,count=1"
    ;;
  t4)
    MACHINE_TYPE="n1-standard-8"
    ACCEL="type=nvidia-tesla-t4,count=1"
    ;;
  *)
    echo "Unsupported --gpu '$GPU_TYPE'. Choose l4, a100, or t4." >&2
    exit 1
    ;;
esac

STARTUP_FILE="$(mktemp /tmp/morph_hrr_startup_XXXXXX.sh)"
trap 'rm -f "$STARTUP_FILE"' EXIT

cat > "$STARTUP_FILE" <<EOF
#!/usr/bin/env bash
set -euo pipefail
exec > >(tee -a /var/log/morph_hrr_train.log) 2>&1

AUTO_STOP="${AUTO_STOP}"
GCS_BUCKET="${GCS_BUCKET}"

cleanup() {
  local rc=\$?
  echo "[morph-hrr] Exiting with status \${rc} at \$(date -u)"
  if [[ -n "\${GCS_BUCKET}" ]]; then
    gsutil -m cp -r /opt/morph-hrr/hf_export "\${GCS_BUCKET%/}/${INSTANCE_NAME}/hf_export" || true
    gsutil cp /var/log/morph_hrr_train.log "\${GCS_BUCKET%/}/${INSTANCE_NAME}/train.log" || true
  fi
  if [[ "\${AUTO_STOP}" == "true" ]]; then
    echo "[morph-hrr] --auto-stop enabled; powering off VM to protect credits."
    sync
    poweroff
  fi
}
trap cleanup EXIT

echo "[morph-hrr] Bootstrapping VM on \$(hostname)..."
nvidia-smi || true

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq && apt-get install -y -qq git curl build-essential pkg-config

# Install Rust & build native AVX2/FMA SIMD library
if ! command -v cargo >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
  export PATH="\$HOME/.cargo/bin:\$PATH"
fi

rm -rf /opt/morph-hrr
git clone --depth 1 --branch "${BRANCH}" "${REPO_URL}" /opt/morph-hrr
cd /opt/morph-hrr
./native/build.sh || echo "[Warn] Native Rust SIMD build skipped; continuing with NumPy/PyTorch."

python3 -m pip install -q --upgrade pip
python3 -m pip install -q transformers accelerate safetensors huggingface_hub datasets
if [[ -n "${WANDB_PROJECT}" ]]; then
  python3 -m pip install -q wandb
fi

if [[ -n "${HF_TOKEN}" ]]; then
  export HF_TOKEN="${HF_TOKEN}"
  export HUGGING_FACE_HUB_TOKEN="${HF_TOKEN}"
fi
if [[ -n "${WANDB_API_KEY}" ]]; then
  export WANDB_API_KEY="${WANDB_API_KEY}"
fi

TRAIN_ARGS=(
  --model_id "${MODEL_ID}"
  --output_dir /opt/morph-hrr/ckpt
  --keep_top_k "${KEEP_TOP_K}"
  --hrr_dim "${HRR_DIM}"
  --steps "${STEPS}"
  --batch_size "${BATCH_SIZE}"
  --grad_accum "${GRAD_ACCUM}"
  --seq_len "${SEQ_LEN}"
  --dataset "${DATASET}"
)
if [[ -n "${WANDB_PROJECT}" ]]; then
  TRAIN_ARGS+=(--wandb_project "${WANDB_PROJECT}")
fi

echo "[morph-hrr] Starting KL + Typo/OOV distillation for ${MODEL_ID}..."
PYTHONPATH=/opt/morph-hrr/src python3 /opt/morph-hrr/training/train_hf_morph_hrr.py "\${TRAIN_ARGS[@]}"

EXPORT_ARGS=(
  --checkpoint_dir /opt/morph-hrr/ckpt
  --out_dir /opt/morph-hrr/hf_export
)
if [[ -n "${PUSH_TO_HUB}" ]]; then
  EXPORT_ARGS+=(--push_to_hub "${PUSH_TO_HUB}")
fi

echo "[morph-hrr] Exporting HuggingFace Hub repository..."
PYTHONPATH=/opt/morph-hrr/src python3 /opt/morph-hrr/training/export_hf_repo.py "\${EXPORT_ARGS[@]}"
echo "[morph-hrr] Pipeline completed successfully!"
EOF

GCLOUD_CMD=(
  gcloud compute instances create "$INSTANCE_NAME"
  --zone="$ZONE"
  --machine-type="$MACHINE_TYPE"
  --accelerator="$ACCEL"
  --image-family=pytorch-latest-gpu
  --image-project=deeplearning-platform-release
  --boot-disk-size="${BOOT_DISK_GB}GB"
  --boot-disk-type=pd-ssd
  --maintenance-policy=TERMINATE
  --scopes=cloud-platform
  --metadata="install-nvidia-driver=True"
  --metadata-from-file="startup-script=${STARTUP_FILE}"
)

if [[ -n "$PROJECT" ]]; then
  GCLOUD_CMD+=(--project="$PROJECT")
fi
if [[ "$SPOT" == "true" ]]; then
  GCLOUD_CMD+=(--provisioning-model=SPOT --instance-termination-action=STOP)
fi

if [[ "$DRY_RUN" == "true" ]]; then
  echo "[Dry Run] Command:"
  printf ' %q' "${GCLOUD_CMD[@]}"
  echo ""
  echo "--- Startup Script ---"
  cat "$STARTUP_FILE"
  exit 0
fi

if ! command -v gcloud >/dev/null 2>&1; then
  echo "Error: 'gcloud' CLI not found. Install Google Cloud SDK or run with --dry_run." >&2
  exit 1
fi

echo "[GCP] Launching ${INSTANCE_NAME} (${MACHINE_TYPE}, ${ACCEL}) in ${ZONE}..."
"${GCLOUD_CMD[@]}"
echo "[GCP] Instance created! Watch logs with:"
echo "  gcloud compute ssh ${INSTANCE_NAME} --zone=${ZONE} -- 'tail -f /var/log/morph_hrr_train.log'"
