#!/bin/bash
#SBATCH --job-name=kafka_vllm_qwen7b
#SBATCH --partition=YOUR_GPU_PARTITION
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=public
#SBATCH --exclude=NODE,NODE,NODE
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/path/to/workspace/AgenticRAG/logs/vllm_%j.out
# Owner-pool alternative (NODE, L40S 48GB; GPUs 0/2/7 known bad):
#   --partition=YOUR_GPU_PARTITION --account=YOUR_ACCOUNT --qos=owner --nodelist=NODE --mem=24G
set -euo pipefail

REPO=/path/to/workspace/AgenticRAG
ENV=/path/to/workspace/envs/phishing_env_cu129
MODEL=Qwen/Qwen2.5-7B-Instruct
export HF_HOME=/path/to/workspace/scratch/hf
export VLLM_USE_FLASHINFER_SAMPLER=0
export TOKENIZERS_PARALLELISM=false

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
if [ "$MEM" -lt 24000 ]; then echo "GPU has ${MEM} MiB < 24GB, abort"; exit 1; fi

VLLM_API_KEY=$(cat "$REPO/.vllm_key" 2>/dev/null || true)
[ -n "$VLLM_API_KEY" ] || { echo "missing $REPO/.vllm_key, abort"; exit 1; }
export VLLM_API_KEY
rm -f "$REPO/logs/vllm_host.txt"

PORT=$((20000 + RANDOM % 20000))
echo "$(hostname):${PORT}" > "$REPO/logs/vllm_host.txt"
echo "serving $MODEL on $(hostname):${PORT}"

exec "$ENV/bin/vllm" serve "$MODEL" \
  --host 0.0.0.0 --port "$PORT" \
  --max-model-len 8192 --max-num-seqs 8 \
  --gpu-memory-utilization 0.90 --dtype auto
