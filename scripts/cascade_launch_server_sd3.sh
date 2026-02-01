#!/bin/bash
# 小模型服务器 (cascade_small)
# 使用0,1号GPU (m_S=2)
# 大模型服务器使用剩余GPU (m_L=TOTAL_CLUSTER_GPUS-2)
# 可以考虑加--profile-on-startup进行一次完整的profile


export CUDA_VISIBLE_DEVICES=0,1,2,3

export LOG_LEVEL="INFO"

python ../hetu_dit/entrypoint/api_server.py \
    --host 127.0.0.1 \
    --port 8000 \
    --adjust_strategy cache \
    --model-class sd3 \
    --model /home/infer/xyf/models/stable-diffusion-3-medium-diffusers \
    --machine_nums 1 \
    --search-mode cascade_small \
    --scheduler-strategy cascade_small \
    --large-model-class sd3 \
    --stage_level \
    --data_parallel_degree 4 \
    --profile-on-startup

