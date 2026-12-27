#!/usr/bin/env bash
# Manage Realizer's 8-GPU FastH3 + async gateway + Cloudflare Tunnel stack on p2.
# Secrets (~/.realizer-p2/origin_secret and ~/.realizer-p2/tunnel_token) remain local on p2.
set -euo pipefail

CMD="${1:-status}"
CONTAINER="${H3_CONTAINER:-h3-fast}"
WORK_DIR="${H3_WORK_DIR:-/data/nvme0n1/h3_work}"
SECRET_DIR="${HOME}/.realizer-p2"

start_stack() {
  mkdir -p "${SECRET_DIR}" "${WORK_DIR}/p2_cloud_logs" "${WORK_DIR}/p2_gateway_media"
  if [ ! -f "${SECRET_DIR}/origin_secret" ]; then
    echo "Missing ${SECRET_DIR}/origin_secret" >&2
    exit 1
  fi
  ORIGIN_SECRET="$(cat "${SECRET_DIR}/origin_secret")"

  docker exec "${CONTAINER}" pkill -f "fasth3-supervisor" >/dev/null 2>&1 || true
  docker exec "${CONTAINER}" pkill -f "server.py" >/dev/null 2>&1 || true
  docker exec "${CONTAINER}" pkill -f "p2_gateway.py" >/dev/null 2>&1 || true
  docker exec "${CONTAINER}" pkill -f "torchrun" >/dev/null 2>&1 || true
  sleep 2

  GPUS="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
  NPROC="${H3_NPROC:-$(awk -F, '{print NF}' <<< "${GPUS}")}"

  docker exec -d \
    -e CUDA_VISIBLE_DEVICES="${GPUS}" \
    -e H3_MODEL_ROOT="${H3_MODEL_ROOT:-/models/MiniMax-H3}" \
    -e H3_LORA_PATH="${H3_LORA_PATH:-/workspace/lora/minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors}" \
    -e H3_PORT="${H3_PORT:-8003}" \
    -e H3_USE_FP8="${H3_USE_FP8:-1}" \
    -e H3_COMPILE="${H3_COMPILE:-1}" \
    "${CONTAINER}" bash -lc "exec -a fasth3-supervisor bash -c 'cd /workspace/fast_h3_engine && while true; do torchrun --nproc_per_node=${NPROC} --master_port=29513 server.py >> /workspace/p2_cloud_logs/fast_h3.log 2>&1; echo \"[SUPERVISOR] FastH3 exited at \$(date -u), restarting in 5s...\" >> /workspace/p2_cloud_logs/fast_h3.log; sleep 5; done'"

  docker exec -d \
    -e P2_GATEWAY_HOST=127.0.0.1 \
    -e P2_GATEWAY_PORT=8010 \
    -e P2_FASTH3_URL="${P2_FL2VA_TURBO4_URL:-http://127.0.0.1:${H3_PORT:-8003}}" \
    -e P2_REF2VA_TURBO4_URL="${P2_REF2VA_TURBO4_URL:-}" \
    -e P2_REF2VA_TURBO8_URL="${P2_REF2VA_TURBO8_URL:-}" \
    -e P2_REF2VA_BASE_URL="${P2_REF2VA_BASE_URL:-}" \
    -e P2_FL2VA_BASE_URL="${P2_FL2VA_BASE_URL:-}" \
    -e P2_FL2VA_TURBO8_URL="${P2_FL2VA_TURBO8_URL:-}" \
    -e P2_MEDIA_DIR=/workspace/p2_gateway_media \
    -e P2_ORIGIN_SECRET="${ORIGIN_SECRET}" \
    "${CONTAINER}" bash -lc "cd /workspace/fast_h3_engine && nohup python3 p2_gateway.py > /workspace/p2_cloud_logs/gateway.log 2>&1 &"

  if [ -x "${HOME}/bin/cloudflared" ] && [ -f "${SECRET_DIR}/tunnel_token" ]; then
    pkill -x cloudflared >/dev/null 2>&1 || true
    sleep 1
    TUNNEL_TOKEN="$(cat "${SECRET_DIR}/tunnel_token")" \
      nohup "${HOME}/bin/cloudflared" tunnel --no-autoupdate --protocol http2 run > "${SECRET_DIR}/cloudflared.log" 2>&1 < /dev/null &
  fi
  echo "Started FastH3 (${NPROC} GPU: ${GPUS}), p2_gateway (:8010), and cloudflared."
}

stop_stack() {
  pkill -x cloudflared >/dev/null 2>&1 || true
  docker exec "${CONTAINER}" pkill -f "fasth3-supervisor" >/dev/null 2>&1 || true
  docker exec "${CONTAINER}" pkill -f "p2_gateway.py" >/dev/null 2>&1 || true
  docker exec "${CONTAINER}" pkill -f "server.py" >/dev/null 2>&1 || true
  docker exec "${CONTAINER}" pkill -f "torchrun" >/dev/null 2>&1 || true
  echo "Stopped FastH3, p2_gateway, and cloudflared."
}

status_stack() {
  echo "=== Gateway / FastH3 ==="
  curl -sS http://127.0.0.1:8010/health || echo "gateway unreachable"
  echo ""
  echo "=== cloudflared ==="
  pgrep -a cloudflared || echo "cloudflared not running"
  echo "=== GPUs ==="
  nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader
}

case "${CMD}" in
  start) start_stack ;;
  stop) stop_stack ;;
  restart) stop_stack; sleep 2; start_stack ;;
  status) status_stack ;;
  *) echo "Usage: $0 {start|stop|restart|status}" >&2; exit 2 ;;
esac
