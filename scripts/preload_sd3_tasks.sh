#!/bin/bash

# ============================================================================
# SD3 任务预加载脚本
# 用于在服务启动后，自动将trace文件中的任务批量提交到任务队列
# ============================================================================

# 默认参数
URL="http://localhost:8000"
TRACE_FILE="../data/sd3_test.txt"
NUM_INFERENCE_STEPS=""
ARRIVAL_WINDOW=60.0

# 显示帮助信息
show_help() {
    cat << EOF
用法: $0 [选项]

选项:
    --url URL                     API服务器地址 (默认: http://localhost:8000)
    --trace-file FILE             Trace文件路径 (默认: ../data/sd3_test.txt)
    --num-inference-steps N       自定义推理步数 (默认: 使用trace文件中的值)
    --arrival-window SECONDS      任务到达时间窗口(秒)，所有任务在过去这段时间内均匀到达 (默认: 10.0)
    -h, --help                    显示此帮助信息

说明:
    此脚本会预先生成所有任务，并为每个任务分配一个到达时间。
    到达时间在 [当前时间 - arrival_window, 当前时间] 范围内均匀分布。
    
    例如，如果有10个任务，arrival_window=10秒，当前时间为T:
    - 第1个任务到达时间: T - 10.0秒
    - 第2个任务到达时间: T - 8.9秒
    - 第3个任务到达时间: T - 7.8秒
    - ...
    - 第10个任务到达时间: T (当前时间)

示例:
    # 使用默认参数（任务在过去10秒内均匀到达）
    $0

    # 指定推理步数为20，任务在过去5秒内到达
    $0 --num-inference-steps 20 --arrival-window 5.0

    # 指定trace文件，任务在过去30秒内到达
    $0 --trace-file ../data/sd3_trace.txt --arrival-window 30.0

    # 所有任务同时到达（窗口为0）
    $0 --arrival-window 0.0 --num-inference-steps 15

EOF
}

# 解析命令行参数
while [[ $# -gt 0 ]]; do
    case $1 in
        --url)
            URL="$2"
            shift 2
            ;;
        --trace-file)
            TRACE_FILE="$2"
            shift 2
            ;;
        --num-inference-steps)
            NUM_INFERENCE_STEPS="$2"
            shift 2
            ;;
        --arrival-window)
            ARRIVAL_WINDOW="$2"
            shift 2
            ;;
        -h|--help)
            show_help
            exit 0
            ;;
        *)
            echo "未知选项: $1"
            echo "使用 --help 查看帮助信息"
            exit 1
            ;;
    esac
done

# 获取脚本所在目录
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_ROOT="$SCRIPT_DIR/.."

# 进入项目根目录
cd "$PROJECT_ROOT" || exit 1

echo "========================================================================"
echo "SD3 任务预加载脚本"
echo "========================================================================"
echo ""
echo "配置信息:"
echo "  服务器地址:      $URL"
echo "  Trace文件:       $TRACE_FILE"
if [ -n "$NUM_INFERENCE_STEPS" ]; then
    echo "  推理步数:        $NUM_INFERENCE_STEPS (自定义)"
else
    echo "  推理步数:        使用trace文件中的值"
fi
echo "  到达时间窗口:    ${ARRIVAL_WINDOW}秒"
echo ""
echo "========================================================================"
echo ""

# 检查trace文件是否存在
if [ ! -f "$TRACE_FILE" ]; then
    echo "错误: Trace文件不存在: $TRACE_FILE"
    exit 1
fi

# 等待服务器就绪
echo "正在检查服务器状态..."
MAX_RETRIES=30
RETRY_COUNT=0
SERVER_READY=false

while [ $RETRY_COUNT -lt $MAX_RETRIES ]; do
    # 尝试连接服务器的健康检查端点
    if curl -s --max-time 2 "$URL/health" > /dev/null 2>&1 || \
       curl -s --max-time 2 "$URL/" > /dev/null 2>&1; then
        SERVER_READY=true
        echo "✓ 服务器已就绪"
        break
    fi
    
    RETRY_COUNT=$((RETRY_COUNT + 1))
    echo "等待服务器启动... ($RETRY_COUNT/$MAX_RETRIES)"
    sleep 2
done

if [ "$SERVER_READY" = false ]; then
    echo "警告: 无法连接到服务器 $URL"
    echo "将继续尝试提交任务..."
    echo ""
fi

# 构建Python命令参数
PYTHON_CMD="python examples/preload_tasks_from_trace.py --url $URL --trace-file $TRACE_FILE --arrival-window $ARRIVAL_WINDOW"

if [ -n "$NUM_INFERENCE_STEPS" ]; then
    PYTHON_CMD="$PYTHON_CMD --num-inference-steps $NUM_INFERENCE_STEPS"
fi

# 执行Python脚本
echo "开始执行任务预加载..."
echo ""
eval $PYTHON_CMD

EXIT_CODE=$?

echo ""
if [ $EXIT_CODE -eq 0 ]; then
    echo "========================================================================"
    echo "✓ 任务预加载完成!"
    echo "========================================================================"
else
    echo "========================================================================"
    echo "✗ 任务预加载失败 (退出码: $EXIT_CODE)"
    echo "========================================================================"
fi

exit $EXIT_CODE

