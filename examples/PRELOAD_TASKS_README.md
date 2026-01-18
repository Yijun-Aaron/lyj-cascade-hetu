# 任务预加载工具使用说明

本工具用于从trace文件中读取预定义的任务，并批量提交到HetuDiT API服务器的任务队列中。

## 文件说明

### 1. `examples/preload_tasks_from_trace.py`
Python脚本，负责解析trace文件并通过HTTP请求将任务提交到API服务器。

**功能特性:**
- 解析标准的Request格式trace文件
- 支持自定义 `num_inference_steps` 参数
- 批量异步提交任务，提高效率
- 可配置批次大小和请求延迟
- 详细的进度显示和错误处理

### 2. `scripts/preload_sd3_tasks.sh`
Bash启动脚本，提供便捷的命令行接口。

**功能特性:**
- 自动检查服务器状态
- 等待服务器就绪后再提交任务
- 友好的命令行参数支持
- 完整的错误处理和状态反馈

## 使用方法

### 方式一: 使用Bash脚本 (推荐)

#### 基本用法
```bash
# 在scripts目录下执行
cd scripts
./preload_sd3_tasks.sh
```

#### 指定推理步数
```bash
# 将所有任务的推理步数设置为20
./preload_sd3_tasks.sh --num-inference-steps 20
```

#### 指定trace文件
```bash
# 使用其他trace文件
./preload_sd3_tasks.sh --trace-file ../data/sd3_trace.txt --num-inference-steps 15
```

#### 指定服务器地址
```bash
# 连接到不同端口的服务器
./preload_sd3_tasks.sh --url http://localhost:8001 --num-inference-steps 10
```

#### 控制提交速率
```bash
# 每批次5个请求，每个请求延迟0.1秒
./preload_sd3_tasks.sh --batch-size 5 --delay 0.1 --num-inference-steps 20
```

#### 查看帮助
```bash
./preload_sd3_tasks.sh --help
```

### 方式二: 直接使用Python脚本

```bash
# 在项目根目录执行
python examples/preload_tasks_from_trace.py \
    --url http://localhost:8000 \
    --trace-file data/sd3_test.txt \
    --num-inference-steps 20 \
    --batch-size 10 \
    --delay 0.0
```

## 参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--url` | API服务器地址 | `http://localhost:8000` |
| `--trace-file` | Trace文件路径 | `../data/sd3_test.txt` (脚本中) |
| `--num-inference-steps` | 自定义推理步数 | 使用trace文件中的值 |
| `--batch-size` | 每批次发送的请求数量 | `10` |
| `--delay` | 每个请求之间的延迟(秒) | `0.0` |

## Trace文件格式

Trace文件应该包含标准的Request格式，每行一个任务：

```python
Request(request_id=0, timestamp=0.0, height=256, width=256, num_frames=1, prompt='A futuristic cityscape', negative_prompt='low quality, blurry', num_inference_steps=8)
Request(request_id=1, timestamp=0.033333, height=512, width=512, num_frames=1, prompt='A medieval village', negative_prompt='low quality, blurry', num_inference_steps=8)
```

**参数说明:**
- `request_id`: 请求ID (整数)
- `timestamp`: 时间戳 (浮点数，目前不影响提交顺序)
- `height`: 图像高度 (整数)
- `width`: 图像宽度 (整数)
- `num_frames`: 帧数 (整数，视频生成时使用)
- `prompt`: 正向提示词 (字符串)
- `negative_prompt`: 负向提示词 (字符串)
- `num_inference_steps`: 推理步数 (整数，可被命令行参数覆盖)

## 使用场景

### 场景1: 服务启动时自动加载任务

在服务启动脚本中添加任务预加载：

```bash
#!/bin/bash
# 启动服务
python -m hetu_dit.entrypoint.api_server --config config.yaml &
SERVER_PID=$!

# 等待服务启动并加载任务
sleep 5
./scripts/preload_sd3_tasks.sh --num-inference-steps 20

# 保持服务运行
wait $SERVER_PID
```

### 场景2: 基准测试

快速生成测试负载：

```bash
# 生成高负载测试
./preload_sd3_tasks.sh \
    --trace-file ../data/sd3_trace.txt \
    --num-inference-steps 50 \
    --batch-size 20 \
    --delay 0.0
```

### 场景3: 不同推理步数对比测试

```bash
# 测试步数=10
./preload_sd3_tasks.sh --num-inference-steps 10

# 等待任务完成后，测试步数=20
./preload_sd3_tasks.sh --num-inference-steps 20

# 测试步数=50
./preload_sd3_tasks.sh --num-inference-steps 50
```

## 工作流程

1. **解析trace文件**: 读取并解析trace文件中的所有任务
2. **覆盖推理步数**: 如果指定了 `--num-inference-steps`，则覆盖所有任务的步数
3. **检查服务器**: 脚本会尝试连接服务器并等待就绪（最多60秒）
4. **批量提交**: 按照指定的批次大小和延迟，异步提交所有任务
5. **状态反馈**: 实时显示每个请求的提交状态和任务ID

## 输出示例

```
======================================================================
任务预加载工具
======================================================================

正在解析trace文件: data/sd3_test.txt
成功解析 20 个请求
使用自定义推理步数: 20

前几个请求示例:
  1. Request(request_id=0, timestamp=0.0, height=256, width=256, ...)
  2. Request(request_id=1, timestamp=0.033333, height=512, width=512, ...)
  3. Request(request_id=2, timestamp=0.066666, height=1024, width=1024, ...)
  ... 还有 17 个请求

开始预加载 20 个任务到服务器: http://localhost:8000
批次大小: 10, 延迟: 0.0s

--- 批次 1/2 (任务 1-10) ---
✓ 请求 0 已接受 (202) - Task ID: task-0_256x256
  [0] 256x256 (frames=1, steps=20) - 耗时 0.05s
✓ 请求 1 已接受 (202) - Task ID: task-1_512x512
  [1] 512x512 (frames=1, steps=20) - 耗时 0.04s
...

======================================================================
所有任务已提交完成!
======================================================================
```

## 注意事项

1. **服务器必须先启动**: 确保API服务器已经启动并可访问
2. **推理步数**: 使用 `--num-inference-steps` 可以统一设置所有任务的推理步数，无论trace文件中的原始值是多少
3. **批次大小**: 较大的批次可以提高提交速度，但可能对服务器造成瞬时压力
4. **延迟控制**: 如果服务器处理能力有限，可以设置 `--delay` 来控制提交速率
5. **任务队列**: 提交的任务会进入服务器的调度队列，按照调度策略执行

## 故障排查

### 问题1: 连接服务器失败
```
错误: 无法连接到服务器 http://localhost:8000
```
**解决方案**: 
- 检查服务器是否已启动
- 验证URL和端口是否正确
- 检查防火墙设置

### 问题2: Trace文件解析失败
```
错误: 未能从trace文件中解析到任何请求
```
**解决方案**:
- 检查文件路径是否正确
- 验证文件格式是否符合要求
- 确保文件不为空

### 问题3: 任务提交失败
```
✗ 请求 5 失败 (状态码: 500)
```
**解决方案**:
- 检查服务器日志了解具体错误
- 验证请求参数是否合法
- 确认服务器资源是否充足

## 扩展使用

### 创建自定义trace文件

```python
# 生成自定义任务
with open('data/my_custom_trace.txt', 'w') as f:
    for i in range(10):
        f.write(f"Request(request_id={i}, timestamp={i*0.1}, "
                f"height=512, width=512, num_frames=1, "
                f"prompt='Test prompt {i}', negative_prompt='', "
                f"num_inference_steps=20)\n")
```

### 与其他工具集成

可以将此工具集成到CI/CD流程或自动化测试脚本中：

```bash
# 在自动化脚本中使用
./preload_sd3_tasks.sh --num-inference-steps 15 && \
echo "Tasks loaded successfully" || \
echo "Failed to load tasks"
```


