"""
预加载任务脚本 - 直接在服务端生成任务
从trace文件中读取任务配置，在指定的时间窗口内均匀分配到达时间，
然后直接调用服务端API将所有任务加入调度队列
"""

import argparse
import asyncio
import time
import os
from typing import List
from aiohttp import ClientSession, ClientTimeout

# 清除代理设置
os.environ["http_proxy"] = ""
os.environ["https_proxy"] = ""
os.environ["HTTP_PROXY"] = ""
os.environ["HTTPS_PROXY"] = ""


class Request:
    """请求对象，用于封装任务参数"""
    
    def __init__(
        self,
        request_id,
        arrival_time,  # 到达时间戳（绝对时间）
        height,
        width,
        num_frames,
        prompt,
        negative_prompt,
        num_inference_steps,
    ):
        self.request_id = request_id
        self.arrival_time = arrival_time  # 任务的到达时间
        self.height = height
        self.width = width
        self.num_frames = num_frames
        self.prompt = prompt
        self.negative_prompt = negative_prompt
        self.num_inference_steps = num_inference_steps

    def __repr__(self):
        return (
            f"Request(request_id={self.request_id}, arrival_time={self.arrival_time:.6f}, "
            f"height={self.height}, width={self.width}, num_frames={self.num_frames}, "
            f"prompt='{self.prompt[:30]}...', num_inference_steps={self.num_inference_steps})"
        )


def parse_trace_file(trace_file: str, custom_steps: int = None) -> List[dict]:
    """
    解析trace文件，生成任务配置列表（不包含到达时间）
    
    Args:
        trace_file: trace文件路径
        custom_steps: 自定义的推理步数，如果为None则使用文件中的值
    
    Returns:
        任务配置字典列表
    """
    task_configs = []
    
    if not os.path.exists(trace_file):
        print(f"错误: 文件 {trace_file} 不存在")
        return task_configs
    
    with open(trace_file, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            try:
                # 解析Request格式
                if line.startswith("Request(") and line.endswith(")"):
                    line = line[8:-1]
                
                # 解析参数
                params = {}
                current_key = None
                current_value = ""
                in_quotes = False
                
                i = 0
                while i < len(line):
                    char = line[i]
                    
                    if char == "'" or char == '"':
                        in_quotes = not in_quotes
                        current_value += char
                        i += 1
                        continue
                    
                    if not in_quotes and char == "=":
                        current_key = current_value.strip()
                        current_value = ""
                        i += 1
                        continue
                    
                    if not in_quotes and char == ",":
                        if current_key:
                            params[current_key] = current_value.strip().strip("'\"")
                        current_key = None
                        current_value = ""
                        i += 1
                        continue
                    
                    current_value += char
                    i += 1
                
                if current_key:
                    params[current_key] = current_value.strip().strip("'\"")
                
                # 创建任务配置
                config = {
                    "request_id": int(params.get("request_id", 0)),
                    "height": int(params.get("height", 512)),
                    "width": int(params.get("width", 512)),
                    "num_frames": int(params.get("num_frames", 1)),
                    "prompt": params.get("prompt", ""),
                    "negative_prompt": params.get("negative_prompt", ""),
                    "num_inference_steps": custom_steps if custom_steps is not None 
                                          else int(params.get("num_inference_steps", 20)),
                }
                
                task_configs.append(config)
                
            except Exception as e:
                print(f"警告: 解析行失败: {line}")
                print(f"错误: {e}")
                continue
    
    return task_configs


def generate_arrival_times(num_tasks: int, arrival_window: float, base_time: float = None) -> List[float]:
    """
    生成均匀分布的到达时间
    
    Args:
        num_tasks: 任务数量
        arrival_window: 到达时间窗口（秒），任务在 [base_time - arrival_window, base_time] 内均匀分布
        base_time: 基准时间（默认为当前时间）
    
    Returns:
        到达时间列表（绝对时间戳）
    """
    if base_time is None:
        base_time = time.time()
    
    if num_tasks == 1:
        return [base_time]
    
    # 在时间窗口内均匀分布
    arrival_times = []
    for i in range(num_tasks):
        # 从 base_time - arrival_window 到 base_time 均匀分布
        arrival_time = base_time - arrival_window + (arrival_window * i / (num_tasks - 1))
        arrival_times.append(arrival_time)
    
    return arrival_times


def create_requests_with_arrival_times(
    task_configs: List[dict], 
    arrival_window: float,
    base_time: float = None
) -> List[Request]:
    """
    根据任务配置和到达时间窗口创建Request对象
    
    Args:
        task_configs: 任务配置列表
        arrival_window: 到达时间窗口（秒）
        base_time: 基准时间（默认为当前时间）
    
    Returns:
        Request对象列表
    """
    num_tasks = len(task_configs)
    arrival_times = generate_arrival_times(num_tasks, arrival_window, base_time)
    
    requests = []
    for config, arrival_time in zip(task_configs, arrival_times):
        req = Request(
            request_id=config["request_id"],
            arrival_time=arrival_time,
            height=config["height"],
            width=config["width"],
            num_frames=config["num_frames"],
            prompt=config["prompt"],
            negative_prompt=config["negative_prompt"],
            num_inference_steps=config["num_inference_steps"],
        )
        requests.append(req)
    
    return requests


async def submit_pregenerated_tasks(
    server: str,
    requests: List[Request],
    session: ClientSession,
) -> None:
    """
    提交预生成的任务到API服务器
    所有任务一次性提交，每个任务携带其到达时间
    
    Args:
        server: 服务器URL
        requests: Request对象列表（已包含到达时间）
        session: aiohttp会话
    """
    headers = {"Content-Type": "application/json", "User-Agent": "Preload Client"}
    url = server + "/preload_tasks"  # 使用专门的预加载endpoint
    
    # 构建任务数据
    tasks_data = []
    for req in requests:
        task = {
            "req_id": str(req.request_id),
            "arrival_time": req.arrival_time,
            "prompt": req.prompt,
            "negative_prompt": req.negative_prompt,
            "height": req.height,
            "width": req.width,
            "num_frames": req.num_frames,
            "num_inference_steps": req.num_inference_steps,
        }
        tasks_data.append(task)
    
    data = {
        "tasks": tasks_data
    }
    
    print(f"正在提交 {len(tasks_data)} 个预生成任务到服务器...")
    
    try:
        async with session.post(url, headers=headers, json=data) as response:
            if response.status == 200:
                result = await response.json()
                print(f"✓ 成功提交 {len(tasks_data)} 个任务")
                print(f"  返回信息: {result.get('message', 'N/A')}")
                return True
            else:
                error_text = await response.text()
                print(f"✗ 提交失败 (状态码: {response.status})")
                print(f"  错误信息: {error_text}")
                return False
    except Exception as e:
        print(f"✗ 提交异常: {e}")
        return False


async def preload_tasks(
    server: str, 
    requests: List[Request],
) -> None:
    """
    预加载任务到API服务器
    
    Args:
        server: 服务器URL
        requests: Request对象列表（包含到达时间）
    """
    timeout = ClientTimeout(total=3600)
    async with ClientSession(timeout=timeout) as session:
        total = len(requests)
        print(f"\n{'='*70}")
        print(f"开始预加载 {total} 个任务到服务器: {server}")
        print(f"{'='*70}\n")
        
        # 显示到达时间分布信息
        if total > 0:
            min_time = min(req.arrival_time for req in requests)
            max_time = max(req.arrival_time for req in requests)
            current_time = time.time()
            
            print(f"任务到达时间分布:")
            print(f"  最早到达: {min_time - current_time:.3f} 秒 (相对于当前)")
            print(f"  最晚到达: {max_time - current_time:.3f} 秒 (相对于当前)")
            print(f"  时间跨度: {max_time - min_time:.3f} 秒")
            print(f"  平均间隔: {(max_time - min_time) / max(total - 1, 1):.3f} 秒\n")
        
        # 一次性提交所有任务
        success = await submit_pregenerated_tasks(server, requests, session)
        
        if success:
            print(f"\n{'='*70}")
            print("✓ 所有任务已成功加载到调度队列!")
            print(f"{'='*70}")
        else:
            print(f"\n{'='*70}")
            print("✗ 任务加载失败")
            print(f"{'='*70}")


def main():
    parser = argparse.ArgumentParser(
        description="从trace文件预加载任务，在指定时间窗口内均匀分配到达时间"
    )
    parser.add_argument(
        "--url",
        type=str,
        default="http://localhost:8000",
        help="API服务器URL (默认: http://localhost:8000)",
    )
    parser.add_argument(
        "--trace-file",
        type=str,
        required=True,
        help="Trace文件路径 (例如: data/sd3_test.txt)",
    )
    parser.add_argument(
        "--num-inference-steps",
        type=int,
        default=None,
        help="自定义推理步数，如果不指定则使用trace文件中的值",
    )
    parser.add_argument(
        "--arrival-window",
        type=float,
        default=10.0,
        help="任务到达时间窗口（秒），任务在过去这段时间内均匀到达 (默认: 10.0)",
    )

    args = parser.parse_args()
    
    print("=" * 70)
    print("任务预加载工具 - 预生成模式")
    print("=" * 70)
    
    # 解析trace文件
    print(f"\n正在解析trace文件: {args.trace_file}")
    task_configs = parse_trace_file(args.trace_file, args.num_inference_steps)
    
    if not task_configs:
        print("错误: 未能从trace文件中解析到任何任务")
        return
    
    print(f"成功解析 {len(task_configs)} 个任务配置")
    
    if args.num_inference_steps is not None:
        print(f"使用自定义推理步数: {args.num_inference_steps}")
    
    # 生成带到达时间的任务
    print(f"\n生成任务到达时间 (时间窗口: {args.arrival_window} 秒)...")
    current_time = time.time()
    requests = create_requests_with_arrival_times(
        task_configs, 
        args.arrival_window,
        base_time=current_time
    )
    
    # 显示前几个任务的详情
    print("\n前几个任务示例:")
    for i, req in enumerate(requests[:3]):
        relative_time = req.arrival_time - current_time
        print(f"  {i+1}. ID={req.request_id}, "
              f"到达时间={relative_time:+.3f}s, "
              f"尺寸={req.height}x{req.width}, "
              f"步数={req.num_inference_steps}")
    if len(requests) > 3:
        print(f"  ... 还有 {len(requests) - 3} 个任务")
    
    # 预加载任务
    asyncio.run(preload_tasks(args.url, requests))
    
    print("\n任务提交完成!")


if __name__ == "__main__":
    main()
