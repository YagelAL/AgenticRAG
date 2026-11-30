#!/bin/bash
# Forward localhost:8000 on the Mac to the running vLLM job. Leave open while using the app.
set -euo pipefail
LOGIN=yagelalfasi@powerslurm-login3.tau.ac.il
REPO=/noamk102/user/yagelalfasi/AgenticRAG
STATE=$(ssh "$LOGIN" "squeue -u yagelalfasi -n kafka_vllm_qwen7b -h -o %T" | head -1)
[ "$STATE" = "RUNNING" ] || { echo "vLLM job not running (state: ${STATE:-none})"; exit 1; }
HOSTPORT=$(ssh "$LOGIN" "cat $REPO/logs/vllm_host.txt")
echo "tunnel localhost:8000 -> $HOSTPORT"
exec ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -L "127.0.0.1:8000:${HOSTPORT}" "$LOGIN"
