#!/bin/bash

# 彻底清理 CUDA 状态的脚本

set -e

echo "=========================================="
echo "彻底清理 CUDA 状态..."
echo "=========================================="

# 1. 停止所有服务
echo "步骤 1: 停止所有服务..."
ps aux | grep "api_server.py" | grep -v grep | awk '{print $2}' | xargs -r kill -9 2>/dev/null || true
ray stop --force 2>/dev/null || true
sleep 2

# 2. 清理所有 GPU 进程
echo ""
echo "步骤 2: 清理所有 GPU 进程..."
GPU_PIDS=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null || true)
if [ -n "$GPU_PIDS" ]; then
    echo "找到 GPU 进程: $GPU_PIDS"
    echo "$GPU_PIDS" | xargs -r kill -9 2>/dev/null || true
    sleep 2
fi

# 3. 清理 Ray 进程
echo ""
echo "步骤 3: 清理 Ray 进程..."
ps aux | grep -E "python.*ray|ray" | grep -v grep | awk '{print $2}' | xargs -r kill -9 2>/dev/null || true
sleep 2

# 4. 清理 Ray 临时文件
echo ""
echo "步骤 4: 清理 Ray 临时文件..."
rm -rf /tmp/ray/* 2>/dev/null || true

# 5. 清理 Python 缓存
echo ""
echo "步骤 5: 清理 Python 缓存..."
find . -type d -name __pycache__ -exec rm -r {} + 2>/dev/null || true
find . -type f -name "*.pyc" -delete 2>/dev/null || true

# 6. 等待资源释放
echo ""
echo "步骤 6: 等待资源释放..."
sleep 3

# 7. 检查 GPU 状态
echo ""
echo "步骤 7: 检查 GPU 状态..."
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader,nounits

# 8. 检查端口状态
echo ""
echo "步骤 8: 检查端口状态..."
if command -v netstat &> /dev/null; then
    PORT_8000=$(netstat -tuln | grep :8000 || true)
    PORT_8001=$(netstat -tuln | grep :8001 || true)
    if [ -n "$PORT_8000" ] || [ -n "$PORT_8001" ]; then
        echo "警告: 端口仍被占用"
        echo "PORT_8000: $PORT_8000"
        echo "PORT_8001: $PORT_8001"
    else
        echo "端口 8000 和 8001 已释放"
    fi
fi

echo ""
echo "=========================================="
echo "CUDA 清理完成！"
echo "=========================================="
echo ""
echo "如果 GPU 内存仍然被占用，可能需要："
echo "1. 重启系统（最彻底的方法）"
echo "2. 或者等待一段时间让 GPU 自动释放内存"
echo ""

