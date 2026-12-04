#!/usr/bin/env bash
# Brev 2x H100 operations helper for SecPatch-Agent (Track 2: ft-gpt-oss x White Circle).
# Uses Halo's prebuilt public.ecr.aws/whitecircle/halo:vllm-0.32.0 (GPU 0) and
# public.ecr.aws/whitecircle/halo:hopper-1.3.0 (GPU 1) via docker-compose.vllm.yml.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

export VLLM_IMAGE="${VLLM_IMAGE:-public.ecr.aws/whitecircle/halo:vllm-0.32.0}"
export TRAIN_IMAGE="${TRAIN_IMAGE:-public.ecr.aws/whitecircle/halo:hopper-1.3.0}"
export VLLM_MODEL="${VLLM_MODEL:-unsloth/gpt-oss-20b-BF16}"
export VLLM_CUDA_DEVICES="${VLLM_CUDA_DEVICES:-0}"
export TRAINER_CUDA_DEVICES="${TRAINER_CUDA_DEVICES:-1}"
export VLLM_PORT="${VLLM_PORT:-8000}"
export VLLM_TP="${VLLM_TP:-1}"
export VLLM_GPU_MEM="${VLLM_GPU_MEM:-0.85}"
export VLLM_MOE_BACKEND="${VLLM_MOE_BACKEND:-triton}"
export VLLM_ENABLE_R3="${VLLM_ENABLE_R3:-1}"
export VLLM_TOOL_PARSER_PLUGIN="${VLLM_TOOL_PARSER_PLUGIN:-/opt/gpt_oss_text_tool_parser.py}"
export VLLM_TOOL_PARSER="${VLLM_TOOL_PARSER:-gpt_oss_text}"
export VLLM_REASONING_PARSER_PLUGIN="${VLLM_REASONING_PARSER_PLUGIN:-/opt/gpt_oss_reasoning_parser.py}"
export VLLM_REASONING_PARSER="${VLLM_REASONING_PARSER:-openai_gptoss}"
export VLLM_CHAT_TEMPLATE="${VLLM_CHAT_TEMPLATE:-/jinja-templates/gpt-oss/gpt-oss-harmony.jinja}"
export HALO_SCRATCH="${HALO_SCRATCH:-/tmp/halo-scratch}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-PHB}"
if [ -z "${HF_TOKEN:-}" ] && [ -f "$HF_HOME/token" ]; then
  export HF_TOKEN="$(cat "$HF_HOME/token")"
fi

mkdir -p "$HALO_SCRATCH" "$HF_HOME"

run_in_trainer() {
  docker run --rm --privileged --gpus all --network host --ipc host \
    -v "$REPO_ROOT:/workspace" \
    -v "$HF_HOME:/root/.cache/huggingface" \
    -v "$HALO_SCRATCH:$HALO_SCRATCH" \
    -w /workspace \
    -e CUDA_VISIBLE_DEVICES="$TRAINER_CUDA_DEVICES" \
    -e PYTHONPATH=/workspace \
    -e HF_HOME=/root/.cache/huggingface \
    -e HF_TOKEN="${HF_TOKEN:-}" \
    -e WHITECIRCLE_API_KEY="${WHITECIRCLE_API_KEY:-}" \
    -e NCCL_DEBUG=WARN \
    -e NCCL_IB_DISABLE=1 \
    -e NCCL_NET=Socket \
    -e NCCL_P2P_LEVEL="$NCCL_P2P_LEVEL" \
    -e NCCL_SOCKET_IFNAME=^docker,veth \
    "$TRAIN_IMAGE" \
    bash -lc "mkdir -p /run/fullproc && mount -t proc proc /run/fullproc 2>/dev/null || true; $*"
}

cmd="${1:-help}"
shift || true

case "$cmd" in
  pull)
    docker pull "$VLLM_IMAGE"
    docker pull "$TRAIN_IMAGE"
    ;;
  start-vllm)
    docker compose -f docker-compose.vllm.yml up -d vllm-server
    echo "Waiting for vLLM on http://127.0.0.1:${VLLM_PORT}/health ..."
    for i in $(seq 1 90); do
      if curl -sf "http://127.0.0.1:${VLLM_PORT}/health" >/dev/null; then
        echo "vLLM ready!"
        exit 0
      fi
      sleep 5
    done
    docker compose -f docker-compose.vllm.yml logs --tail=80 vllm-server
    exit 1
    ;;
  stop-vllm)
    docker compose -f docker-compose.vllm.yml down --remove-orphans
    ;;
  logs-vllm)
    docker compose -f docker-compose.vllm.yml logs --tail=80 vllm-server
    ;;
  test)
    run_in_trainer "pytest projects/secpatch/tests/test_secpatch_env.py -v"
    ;;
  eval-dev)
    MODEL="${1:-$VLLM_MODEL}"
    OUT="${2:-artifacts/eval_dev.json}"
    run_in_trainer "python projects/secpatch/eval_secpatch.py --dataset data/secpatch/dev.jsonl --base-url http://127.0.0.1:${VLLM_PORT}/v1 --model '${MODEL}' --seeds 42 --max-turns 8 --sandbox-backend bubblewrap --workers 8 --out '${OUT}'"
    ;;
  eval-full)
    MODEL="${1:-$VLLM_MODEL}"
    OUT="${2:-artifacts/eval_full.json}"
    TRAJ="${3:-artifacts/eval_trajectories.jsonl}"
    run_in_trainer "python projects/secpatch/eval_secpatch.py --dataset data/secpatch/eval.jsonl --base-url http://127.0.0.1:${VLLM_PORT}/v1 --model '${MODEL}' --seeds 42,43,44 --max-turns 8 --sandbox-backend bubblewrap --workers 8 --out '${OUT}' --save-trajectories '${TRAJ}'"
    ;;
  eval-retention)
    MODEL="${1:-$VLLM_MODEL}"
    OUT="${2:-artifacts/eval_retention.json}"
    run_in_trainer "python projects/secpatch/eval_retention.py --base-url http://127.0.0.1:${VLLM_PORT}/v1 --model '${MODEL}' --gsm8k-n 100 --mmlu-pro-n 100 --workers 8 --out '${OUT}'"
    ;;
  sync-wc-policies)
    ENV_ID="${1:?Pass White Circle environment_id}"
    REGION="${2:-us}"
    EXTRA="${3:-}"
    run_in_trainer "python scripts/before_training/create_whitecircle_policies.py --environment-id '${ENV_ID}' --policies projects/secpatch/policies.json --region '${REGION}' ${EXTRA}"
    ;;
  train)
    CFG="${1:?Pass config yaml path}"
    run_in_trainer "torchrun --nproc_per_node=1 projects/secpatch/train.py '${CFG}'"
    ;;
  *)
    echo "Usage: bash projects/secpatch/brev_ops.sh {pull|start-vllm|stop-vllm|logs-vllm|test|eval-dev|eval-full|eval-retention|sync-wc-policies|train <cfg>}"
    exit 1
    ;;
esac
