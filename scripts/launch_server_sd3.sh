#!/bin/bash
# 使用0,1,2号GPU而不是1,2,3，避开可能有问题的高编号GPU
export CUDA_VISIBLE_DEVICES=0,1,2
export LOG_LEVEL="INFO"

python ../hetu_dit/entrypoint/api_server.py \
    --host 127.0.0.1 \
    --port 8000 \
    --adjust_strategy cache \
    --model-class sd3 \
    --model /home/infer/xyf/models/stable-diffusion-3-medium-diffusers \
    --machine_nums 1 \
    --search-mode multi_machine_efficient_ilp \
    --scheduler-strategy fifo \
    --stage_level \
    --data_parallel_degree 3