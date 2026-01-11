#!/bin/bash

# 清除所有占据 GPU 的任务

set -e

echo "=========================================="
echo "清除所有占据 GPU 的任务..."
echo "=========================================="

# 1. 查找所有使用 GPU 的进程
echo "步骤 1: 查找所有使用 GPU 的进程..."
GPU_PIDS=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null || true)

if [ -z "$GPU_PIDS" ]; then
    echo "未找到使用 GPU 的进程"
else
    echo "找到以下 GPU 进程:"
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null || true
    
    echo ""
    echo "步骤 2: 强制终止这些进程..."
    for pid in $GPU_PIDS; do
        if ps -p $pid > /dev/null 2>&1; then
            echo "终止进程 $pid..."
            kill -9 $pid 2>/dev/null || true
        else
            echo "进程 $pid 已不存在"
        fi
    done
    sleep 2
fi

# 2. 查找所有 Python 进程（可能使用 GPU）
echo ""
echo "步骤 3: 查找可能使用 GPU 的 Python 进程..."
PYTHON_PIDS=$(ps aux | grep -E "python.*api_server|python.*hetu_dit|python.*ray" | grep -v grep | awk '{print $2}' || true)

if [ -n "$PYTHON_PIDS" ]; then
    echo "找到以下 Python 进程:"
    ps aux | grep -E "python.*api_server|python.*hetu_dit|python.*ray" | grep -v grep
    
    echo ""
    echo "终止这些 Python 进程..."
    for pid in $PYTHON_PIDS; do
        if ps -p $pid > /dev/null 2>&1; then
            echo "终止进程 $pid..."
            kill -9 $pid 2>/dev/null || true
        fi
    done
    sleep 2
fi

# 3. 停止 Ray 集群
echo ""
echo "步骤 4: 停止 Ray 集群..."
ray stop --force 2>/dev/null || true
sleep 2

# 4. 清理所有 Ray 进程
echo ""
echo "步骤 5: 清理所有 Ray 进程..."
RAY_PIDS=$(ps aux | grep -E "ray" | grep -v grep | awk '{print $2}' || true)
if [ -n "$RAY_PIDS" ]; then
    echo "找到 Ray 进程: $RAY_PIDS"
    echo "$RAY_PIDS" | xargs -r kill -9 2>/dev/null || true
    sleep 2
fi

# 5. 使用 fuser 强制释放 NVIDIA 设备
echo ""
echo "步骤 6: 强制释放 NVIDIA 设备..."
for dev in /dev/nvidia*; do
    if [ -e "$dev" ]; then
        fuser -k "$dev" 2>/dev/null || true
    fi
done
sleep 2

# 6. 再次检查 GPU 进程
echo ""
echo "步骤 7: 再次检查 GPU 进程..."
REMAINING_PIDS=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null || true)
if [ -n "$REMAINING_PIDS" ]; then
    echo "警告: 仍有进程占用 GPU:"
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null || true
    echo "尝试再次强制终止..."
    for pid in $REMAINING_PIDS; do
        kill -9 $pid 2>/dev/null || true
    done
    sleep 2
else
    echo "所有 GPU 进程已清除"
fi

# 7. 显示最终 GPU 状态
echo ""
echo "步骤 8: 最终 GPU 状态..."
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader,nounits

# 8. 清理 Ray 临时文件
echo ""
echo "步骤 9: 清理 Ray 临时文件..."
rm -rf /tmp/ray/* 2>/dev/null || true

echo ""
echo "=========================================="
echo "GPU 清理完成！"
echo "=========================================="
echo ""
echo "如果 GPU 内存仍然显示被占用，可能是："
echo "1. GPU 驱动层面的缓存（会逐渐释放）"
echo "2. 需要等待几分钟让驱动自动清理"
echo "3. 或者需要重启系统（最彻底的方法）"
echo ""

