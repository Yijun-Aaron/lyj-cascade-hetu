#!/bin/bash
# 大模型服务器 (cascade_large)
# 使用0,1,2号GPU (m_L=3)
# 接收从小模型 cascade 过来的任务，使用原始deadline保持SLO一致性

export CUDA_VISIBLE_DEVICES=4,5,6,7
export LOG_LEVEL="INFO"

python ../hetu_dit/entrypoint/api_server.py \
    --host 127.0.0.1 \
    --port 8001 \
    --adjust_strategy cache \
    --model-class sd3 \
    --model /home/infer/xyf/models/stable-diffusion-3-medium-diffusers \
    --machine_nums 1 \
    --search-mode cascade_large \
    --scheduler-strategy cascade_large \
    --stage_level \
    --data_parallel_degree 4 \
    --profile-on-startup