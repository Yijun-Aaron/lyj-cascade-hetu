#!/bin/bash

# 重启服务脚本：清理 CUDA 状态并重启服务

set -e

echo "=========================================="
echo "开始重启服务..."
echo "=========================================="

# 1. 停止所有运行中的服务
echo "步骤 1: 停止运行中的服务..."

# 查找并停止 API 服务器进程
echo "查找 API 服务器进程..."
API_PIDS=$(ps aux | grep "api_server.py" | grep -v grep | awk '{print $2}' || true)
if [ -n "$API_PIDS" ]; then
    echo "找到 API 服务器进程: $API_PIDS"
    echo "$API_PIDS" | xargs kill -9 2>/dev/null || true
    sleep 2
    echo "API 服务器已停止"
else
    echo "未找到运行中的 API 服务器"
fi

# 2. 停止 Ray 集群
echo ""
echo "步骤 2: 停止 Ray 集群..."
ray stop --force 2>/dev/null || true
sleep 2

# 3. 清理 CUDA 状态
echo ""
echo "步骤 3: 清理 CUDA 状态..."

# 使用 nvidia-smi 重置 GPU（如果可用）
if command -v nvidia-smi &> /dev/null; then
    echo "检查 GPU 状态..."
    nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader,nounits
    
    # 清理 Python 进程占用的 GPU 内存
    echo "清理 GPU 进程..."
    GPU_PIDS=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null || true)
    if [ -n "$GPU_PIDS" ]; then
        echo "找到 GPU 进程: $GPU_PIDS"
        echo "$GPU_PIDS" | xargs kill -9 2>/dev/null || true
        sleep 2
    fi
else
    echo "nvidia-smi 不可用，跳过 GPU 清理"
fi

# 清理 Python 缓存
echo "清理 Python 缓存..."
find . -type d -name __pycache__ -exec rm -r {} + 2>/dev/null || true
find . -type f -name "*.pyc" -delete 2>/dev/null || true

# 4. 等待一段时间确保资源释放
echo ""
echo "步骤 4: 等待资源释放..."
sleep 3

# 5. 检查端口是否释放
echo ""
echo "步骤 5: 检查端口状态..."
if command -v netstat &> /dev/null; then
    PORT_8000=$(netstat -tuln | grep :8000 || true)
    PORT_8001=$(netstat -tuln | grep :8001 || true)
    if [ -n "$PORT_8000" ] || [ -n "$PORT_8001" ]; then
        echo "警告: 端口 8000 或 8001 仍被占用"
        echo "PORT_8000: $PORT_8000"
        echo "PORT_8001: $PORT_8001"
    else
        echo "端口 8000 和 8001 已释放"
    fi
fi

echo ""
echo "=========================================="
echo "清理完成！"
echo "=========================================="
echo ""
echo "现在可以启动服务："
echo "1. 启动 8000 端口服务（基础模型）:"
echo "   cd scripts && bash launch_server_sd3.sh"
echo ""
echo "2. 启动 8001 端口服务（更好的模型）:"
echo "   cd scripts && bash launch_server_sd3_mock_better_model.sh"
echo ""
echo "或者使用以下命令在后台启动："
echo "   cd scripts && nohup bash launch_server_sd3.sh > ../logs/server_8000.log 2>&1 &"
echo "   cd scripts && nohup bash launch_server_sd3_mock_better_model.sh > ../logs/server_8001.log 2>&1 &"
echo ""

