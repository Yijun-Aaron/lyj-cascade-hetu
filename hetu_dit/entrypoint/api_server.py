import argparse
import ssl
from typing import Any, Optional, Dict
import time
import torch
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
import uvicorn
import asyncio
import copy
import os
import math
import traceback
import random
import aiohttp
import glob
from PIL import Image
import io
from hetu_dit.engine.async_serving_engine import AsyncServingEngine, executor_timing_logs, executor_timing_lock, wait_for_executor_timing
from hetu_dit.config import hetuDiTArgs, EngineConfig, InputConfig, ServingConfig
from diffusers import StableDiffusion3Pipeline
from diffusers import CogVideoXPipeline
from diffusers import FluxPipeline
from diffusers import HunyuanDiTPipeline
from diffusers import HunyuanVideoPipeline
from hetu_dit.logger import init_logger
from hetu_dit.config.config import EngineConfig, InputConfig, ParallelConfig
from hetu_dit.core.request_manager.scheduler import Scheduler
import threading
from hetu_dit.model_profiler import ModelProfiler
from hetu_dit.profiler import global_profiler
from tqdm.asyncio import tqdm
from hetu_dit.utils import create_new_config, make_profile_key

from hetu_dit.entrypoint.utils import get_loopback_host

logger = init_logger(__name__)
TIMEOUT_KEEP_ALIVE = 10  # seconds.
app = FastAPI()
engine = None

results_store = {}

PROFILE_ON_STARTUP = False
PROFILE_REPEAT_TIMES = 1

# Task logging storage
task_logs = {}
task_logs_lock = threading.Lock()
LOG_FILE_PATH = os.path.join(
    os.path.dirname(__file__), "../../scripts/results/task_logs.txt"
)

# Cascade parallelism data for FIFO comparison
CASCADE_LOG_PATH = os.path.join(
    os.path.dirname(__file__), "../../scripts/results/task_logs_cascade.txt"
)
cascade_parallelism_data = {}  # Dict: {size_key: [list of k values]}
cascade_data_indices = {}  # Dict: {size_key: current_index}
cascade_data_lock = threading.Lock()


def _update_result(task_id: str, *, status: str, output: Optional[str] = None) -> None:
    results_store.setdefault(task_id, {})
    results_store[task_id]["status"] = status
    if output is not None:
        results_store[task_id]["output"] = output


_parallel_strategy_cache = None
_parallel_strategy_lock = threading.Lock()


def _log_parallel_parameters(task_id: str, parallel_config: ParallelConfig) -> None:
    logger.info(
        "[API Server] Task %s parallel parameters: dp=%s, ulysses=%s, ring=%s, tp=%s, pp=%s",
        task_id,
        parallel_config.dp_config.dp_degree,
        parallel_config.sp_config.ulysses_degree,
        parallel_config.sp_config.ring_degree,
        parallel_config.tp_config.tp_degree,
        parallel_config.pp_config.pp_degree,
    )


def load_cascade_parallelism_data():
    """Load parallelism data from task_logs_cascade.txt for FIFO comparison.
    
    Parses the file to extract image size and First K (parallelism) for each task.
    Organizes data by size for efficient lookup.
    """
    global cascade_parallelism_data, cascade_data_indices
    cascade_parallelism_data = {}
    cascade_data_indices = {}
    
    try:
        if not os.path.exists(CASCADE_LOG_PATH):
            logger.warning(f"[Cascade Data] File not found: {CASCADE_LOG_PATH}")
            return
        
        with open(CASCADE_LOG_PATH, 'r') as f:
            content = f.read()
        
        # Split by empty lines to get individual task records
        records = [r.strip() for r in content.split('\n\n') if r.strip()]
        
        total_loaded = 0
        for record in records:
            try:
                # Extract image path to get size
                if 'Image:' in record:
                    image_match = record.split('Image:')[1].split(',')[0].strip()
                    # Extract size from filename like "task-task-30_256x128_retry_256x128.png"
                    # Find pattern like "512x128" or "256x256"
                    import re
                    size_pattern = r'_(\d+)x(\d+)_'
                    match = re.search(size_pattern, image_match)
                    if match:
                        width = int(match.group(1))
                        height = int(match.group(2))
                        size_key = f"{width}x{height}"
                    else:
                        # Try pattern at the end like "256x128.png"
                        size_pattern = r'_(\d+)x(\d+)\.png'
                        match = re.search(size_pattern, image_match)
                        if match:
                            width = int(match.group(1))
                            height = int(match.group(2))
                            size_key = f"{width}x{height}"
                        else:
                            continue
                else:
                    continue
                
                # Extract First K
                first_k = None
                if 'First K:' in record:
                    first_k_str = record.split('First K:')[1].split(',')[0].strip()
                    try:
                        first_k = int(first_k_str)
                    except ValueError:
                        first_k = None
                
                if first_k is not None:
                    # Group by size
                    if size_key not in cascade_parallelism_data:
                        cascade_parallelism_data[size_key] = []
                        cascade_data_indices[size_key] = 0
                    
                    cascade_parallelism_data[size_key].append(first_k)
                    total_loaded += 1
                    
            except Exception as e:
                logger.debug(f"[Cascade Data] Error parsing record: {e}")
                continue
        
        logger.info(f"[Cascade Data] Loaded {total_loaded} parallelism records for {len(cascade_parallelism_data)} different sizes")
        for size, k_list in sorted(cascade_parallelism_data.items()):
            logger.debug(f"[Cascade Data]   {size}: {len(k_list)} records")
        
    except Exception as e:
        logger.error(f"[Cascade Data] Error loading cascade parallelism data: {e}")
        traceback.print_exc()


def get_next_cascade_parallelism(width: int, height: int) -> Optional[int]:
    """Get the next matching parallelism degree from cascade data.
    
    Args:
        width: Image width
        height: Image height
    
    Returns:
        Parallelism degree (First K) or None if no match found
    """
    global cascade_data_indices
    
    with cascade_data_lock:
        size_key = f"{width}x{height}"
        
        # Check if this size exists in cascade data
        if size_key not in cascade_parallelism_data:
            logger.warning(f"[Cascade Data] Size {size_key} not found in cascade data")
            return None
        
        # Get current index for this size
        current_idx = cascade_data_indices.get(size_key, 0)
        k_list = cascade_parallelism_data[size_key]
        
        # Check if we have unused data for this size
        if current_idx >= len(k_list):
            logger.warning(f"[Cascade Data] All {len(k_list)} parallelism records for size {size_key} have been used")
            return None
        
        # Get k value and increment index
        k = k_list[current_idx]
        cascade_data_indices[size_key] = current_idx + 1
        
        logger.info(f"[Cascade Data] Using parallelism k={k} for size {size_key} ({current_idx+1}/{len(k_list)})")
        return k



def _schedule_task(coro: Any, *, description: str) -> asyncio.Task:
    task = asyncio.create_task(coro)
    logger.debug("Scheduled %s; total tasks=%d", description, len(asyncio.all_tasks()))
    return task


async def score_image_async(
    task_id: str, prompt: str, image_path: str, max_retries: int = 3
):
    """异步对生成的图片进行打分

    Args:
        task_id: 任务ID
        prompt: 提示词
        image_path: 图片路径
        max_retries: 最大重试次数
    """
    logger.info(
        f"[Score] Starting to score image for task {task_id}, path: {image_path}"
    )

    for attempt in range(max_retries):
        try:
            # 在打分前再次验证图片完整性
            try:
                with Image.open(image_path) as img:
                    img.verify()
                with Image.open(image_path) as img:
                    img.load()
            except Exception as img_error:
                logger.warning(
                    f"[Score] Task {task_id} - Image verification before scoring failed (attempt {attempt+1}/{max_retries}): {img_error}"
                )
                if attempt < max_retries - 1:
                    await asyncio.sleep(0.5)
                    continue
                else:
                    return None

            score_api_url = "http://127.0.0.1:5000/score"
            payload = {"prompt": prompt, "image_path": image_path}

            logger.debug(
                f"[Score] Sending request to {score_api_url} with prompt: {prompt[:50]}... (attempt {attempt+1}/{max_retries})"
            )
            # Create connector with trust_env=False to ignore proxy environment variables
            connector = aiohttp.TCPConnector(force_close=True)
            async with aiohttp.ClientSession(connector=connector, trust_env=False) as session:
                async with session.post(
                    score_api_url,
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=30),
                ) as response:
                    if response.status == 200:
                        result = await response.json()
                        score = result.get("score", None)
                        logger.info(
                            f"[Task {task_id}] Image score: {score} (image: {image_path})"
                        )
                        return score
                    else:
                        error_text = await response.text()
                        logger.warning(
                            f"[Score] Task {task_id} - Failed to score image: HTTP {response.status}, Response: {error_text}"
                        )

                        # 如果是图片截断错误，重试
                        if "truncated" in error_text.lower() and attempt < max_retries - 1:
                            logger.warning(
                                f"[Score] Task {task_id} - Image truncated error, retrying in 0.5s..."
                            )
                            await asyncio.sleep(0.5)
                            continue

                        logger.warning(
                            f"[Task {task_id}] Failed to score image: HTTP {response.status}"
                        )
                        return None
        except asyncio.TimeoutError:
            logger.warning(
                f"[Score] Task {task_id} - Timeout (attempt {attempt+1}/{max_retries})"
            )
            if attempt < max_retries - 1:
                await asyncio.sleep(0.5)
                continue
            return None
        except Exception as e:
            logger.error(
                f"[Score] Task {task_id} - Error scoring image (attempt {attempt+1}/{max_retries}): {e}"
            )
            if attempt < max_retries - 1:
                await asyncio.sleep(0.5)
                continue
            traceback.print_exc()
            return None

    return None


def write_task_log_to_file(task_id: str, log_data: Dict[str, Any]):
    """将任务日志写入文件

    Args:
        task_id: 任务ID
        log_data: 日志数据字典
    """
    try:
        # 确保results目录存在
        log_dir = os.path.dirname(LOG_FILE_PATH)
        os.makedirs(log_dir, exist_ok=True)

        # 构造日志行
        retry = log_data.get("retry", False)
        log_line = (
            f"Prompt: {log_data.get('prompt', 'N/A')}, "
            f"Image: {log_data.get('image_path', 'N/A')}, "
            f"Arrival: {log_data.get('arrival_time', 'N/A')}, "
            f"Deadline: {log_data.get('deadline', 'N/A')}, "
            f"First Start: {log_data.get('first_start', 'N/A')}, "
            f"First End: {log_data.get('first_end', 'N/A')}, "
            f"First Score: {log_data.get('first_score', 'N/A')}, "
            f"First K: {log_data.get('first_k', 'N/A')}, "
        )

        if retry:
            log_line += (
                f"\nSecond Start: {log_data.get('second_start', 'N/A')}, "
                f"\nSecond End: {log_data.get('second_end', 'N/A')}, "
                f"Second Score: {log_data.get('second_score', 'N/A')}, "
                f"Second K: {log_data.get('second_k', 'N/A')}, "
            )

        log_line += f"Retry: {retry}\n"

        # 写入文件
        with open(LOG_FILE_PATH, "a") as f:
            f.write(log_line)
            f.write("\n")  # 额外的空行分隔

        logger.debug(f"[Log] Task {task_id} log written to {LOG_FILE_PATH}")
    except Exception as e:
        logger.error(f"[Log] Error writing task log for {task_id}: {e}")
        traceback.print_exc()


async def update_task_timing_from_executor(task_id: str, image_path: str):
    """从 executor_timing_logs 获取时间并更新到 task_logs

    使用 asyncio.Event 确定性地等待 executor 完成，无需轮询。

    Args:
        task_id: 任务ID
        image_path: 图片路径
    """
    # 查找对应的原始任务ID（处理重试任务情况）
    original_task_id = task_id
    is_retry_task = False
    with task_logs_lock:
        for orig_id, log_data in task_logs.items():
            if log_data.get("second_task_id") == task_id:
                original_task_id = orig_id
                is_retry_task = True
                break

        if original_task_id not in task_logs:
            return

    # 确定性地等待 executor 完成并获取时间
    await wait_for_executor_timing(task_id)
    
    # 从 executor_timing_logs 获取时间信息
    with executor_timing_lock:
        timing = executor_timing_logs.get(task_id, {})
        executor_start = timing.get("executor_start_time")
        executor_end = timing.get("executor_end_time")

    # 更新 task_logs
    with task_logs_lock:
        if original_task_id not in task_logs:
            return

        if is_retry_task:
            # 重试任务，更新 second_start 和 second_end
            if executor_start:
                task_logs[original_task_id]["second_start"] = executor_start
            if executor_end:
                task_logs[original_task_id]["second_end"] = executor_end
            # 更新最终图片路径
            if image_path and image_path != "success":
                task_logs[original_task_id]["image_path"] = image_path
            logger.debug(
                f"[Timing] Updated retry task {original_task_id}: Second Start={executor_start}, Second End={executor_end}"
            )
        else:
            # 首次任务，更新 first_start 和 first_end
            if executor_start:
                task_logs[original_task_id]["first_start"] = executor_start
            if executor_end:
                task_logs[original_task_id]["first_end"] = executor_end
            # 更新图片路径
            if image_path and image_path != "success":
                task_logs[original_task_id]["image_path"] = image_path
            logger.debug(
                f"[Timing] Updated task {original_task_id}: First Start={executor_start}, First End={executor_end}"
            )


def update_task_score(task_id: str, score: float):
    """更新任务分数到 task_logs

    Args:
        task_id: 任务ID
        score: 分数
    """
    with task_logs_lock:
        # 查找对应的原始任务ID
        original_task_id = task_id
        is_retry_task = False
        for orig_id, log_data in task_logs.items():
            if log_data.get("second_task_id") == task_id:
                original_task_id = orig_id
                is_retry_task = True
                break

        if original_task_id not in task_logs:
            return

        if is_retry_task:
            task_logs[original_task_id]["second_score"] = score
            logger.debug(f"[Score] Updated retry task {original_task_id}: Second Score={score}")
        else:
            task_logs[original_task_id]["first_score"] = score
            logger.debug(f"[Score] Updated task {original_task_id}: First Score={score}")


def finalize_and_write_task_log(task_id: str):
    """完成任务日志并写入文件

    Args:
        task_id: 任务ID
    """
    with task_logs_lock:
        # 查找对应的原始任务ID
        original_task_id = task_id
        for orig_id, log_data in task_logs.items():
            if log_data.get("second_task_id") == task_id:
                original_task_id = orig_id
                break

        if original_task_id in task_logs:
            log_data = task_logs[original_task_id].copy()
            write_task_log_to_file(original_task_id, log_data)
            # 清理已写入的日志
            del task_logs[original_task_id]


async def forward_to_better_model(
    task_id: str, input_config: InputConfig, original_score: float, target_port: int = 8001,
    original_ddl: int = None
):
    """将请求转发到更好的模型服务器重新生成

    Args:
        task_id: 原始任务ID
        input_config: 输入配置
        original_score: 原始模型的得分
        target_port: 目标服务器端口，默认8001
        original_ddl: 原始任务的deadline (Unix timestamp)，用于cascade调度保持SLO一致
    """
    logger.info(
        f"[Forward] Task {task_id} - Score {original_score} < 0.7, forwarding to Better Model (port {target_port})"
    )

    # 获取原始任务的时间信息，传递给 Better Model
    original_log_data = {}
    with task_logs_lock:
        if task_id in task_logs:
            task_logs[task_id]["retry"] = True
            task_logs[task_id]["first_score"] = original_score
            # 复制原始任务的信息
            original_log_data = {
                "arrival_time": task_logs[task_id].get("arrival_time"),
                "first_start": task_logs[task_id].get("first_start"),
                "first_end": task_logs[task_id].get("first_end"),
                "first_score": original_score,
                "image_path": task_logs[task_id].get("image_path"),
                # 传递小模型的并行度 k（用于最终日志里填 First K）
                "first_k": task_logs[task_id].get("first_k"),
            }

    try:
        # 直接使用 127.0.0.1 而不是 get_loopback_host()，确保与服务监听地址一致
        target_host = "127.0.0.1"
        target_api_url = f"http://{target_host}:{target_port}/generate"

        # 构造请求参数，添加 original_task_id、is_retry 标记和原始任务信息
        payload = {
            "req_id": f"{task_id}_retry",
            "prompt": input_config.prompt,
            "negative_prompt": input_config.negative_prompt,
            "height": input_config.height,
            "width": input_config.width,
            "num_frames": input_config.num_frames,
            "num_inference_steps": 50,
            "seed": input_config.seed,
            "original_task_id": task_id,  # 传递原始任务ID
            "is_retry": True,  # 标记为重试任务
            # 传递原始任务的时间和分数信息
            "original_arrival_time": original_log_data.get("arrival_time"),
            "original_first_start": original_log_data.get("first_start"),
            "original_first_end": original_log_data.get("first_end"),
            "original_first_score": original_log_data.get("first_score"),
            "original_first_k": original_log_data.get("first_k"),
            # 传递原始deadline以保持cascade调度的SLO一致性
            "original_ddl": original_ddl,
        }

        logger.debug(
            f"[Forward] Sending request to {target_api_url} with prompt: {input_config.prompt[:50]}..."
        )
        # 创建 connector 并设置 trust_env=False 来忽略代理环境变量
        connector = aiohttp.TCPConnector(force_close=True)
        async with aiohttp.ClientSession(connector=connector, trust_env=False) as session:
            async with session.post(target_api_url, json=payload) as response:
                if response.status == 202:
                    result = await response.json()
                    new_task_id = result.get("task_id", None)
                    logger.info(
                        f"[Task {task_id}] Forwarded to Better Model (port {target_port}) with new task_id: {new_task_id}, original score: {original_score}"
                    )
                    return new_task_id
                else:
                    error_text = await response.text()
                    logger.error(
                        f"[Forward] Task {task_id} - Failed to forward: HTTP {response.status}, Response: {error_text}"
                    )
                    return None
    except Exception as e:
        logger.error(f"[Forward] Task {task_id} - Error forwarding to Better Model: {e}")
        traceback.print_exc()
        return None


async def verify_image_integrity(
    image_path: str, task_id: str, max_retries: int = 3
) -> bool:
    """验证图片文件完整性

    Args:
        image_path: 图片文件路径
        task_id: 任务ID
        max_retries: 最大重试次数

    Returns:
        bool: 图片是否完整且可读
    """
    for attempt in range(max_retries):
        try:
            # 检查文件大小是否稳定（两次检查间隔0.1秒）
            size1 = os.path.getsize(image_path)
            await asyncio.sleep(0.1)
            size2 = os.path.getsize(image_path)

            if size1 != size2:
                logger.debug(
                    f"[Verify] Task {task_id} - File size changing (attempt {attempt+1}/{max_retries})"
                )
                await asyncio.sleep(0.2)
                continue

            # 尝试用PIL打开图片验证完整性
            with Image.open(image_path) as img:
                img.verify()  # 验证图片完整性

            # 再次打开图片确保可以正常加载（verify后需要重新打开）
            with Image.open(image_path) as img:
                img.load()  # 强制加载图片数据

            logger.debug(f"[Verify] Task {task_id} - Image integrity verified successfully")
            return True

        except (OSError, IOError) as e:
            logger.debug(
                f"[Verify] Task {task_id} - Image verification failed (attempt {attempt+1}/{max_retries}): {str(e)}"
            )
            if attempt < max_retries - 1:
                await asyncio.sleep(0.3)
            else:
                logger.warning(
                    f"[Verify] Task {task_id} - Image verification failed after {max_retries} attempts"
                )
                return False
        except Exception as e:
            logger.error(
                f"[Verify] Task {task_id} - Unexpected error during verification: {str(e)}"
            )
            traceback.print_exc()
            return False

    return False


def find_machine_ilde_num(
    detect_meta: dict, constrained_worker_ids: list[int] = None
) -> int:
    from collections import defaultdict

    machine_workers = defaultdict(list)

    # Assign workers that meet the constraints to the corresponding machine
    for worker_id, info in detect_meta.items():
        num = int(worker_id.replace("Worker", ""))

        if constrained_worker_ids is not None and num not in constrained_worker_ids:
            continue

        machine_id = num // 8
        machine_workers[machine_id].append(info["state"])

    if not machine_workers:
        raise ValueError("No valid workers found in constrained_worker_ids.")

    # Count the number of busy workers in each machine
    busy_counts = {}
    idle_count = []
    for machine_id, states in machine_workers.items():
        busy_count = sum(1 for state in states if state == "busy")
        # busy_counts[machine_id] = 8 - busy_count
        idle_count.append(8 - busy_count)

    return idle_count


@app.on_event("startup")
async def startup():
    logger.info("Server starting up...")
    # init
    global engine
    await engine.init_all_executors()
    await engine.init_monitor()
    
    # Load cascade parallelism data for FIFO comparison
    if scheduler.strategy_name == "fifo":
        logger.info("[Startup] Loading cascade parallelism data for FIFO comparison...")
        load_cascade_parallelism_data()
    
    if PROFILE_ON_STARTUP:
        logger.info("Startup profiling enabled (repeat=%d)", PROFILE_REPEAT_TIMES)
        await profile_task(repeat_times=PROFILE_REPEAT_TIMES)
    logger.info("Server initialization complete")
    _schedule_task(process_queue(), description="process_queue")
    if engine.search_mode == "fix":
        scanner_task = _schedule_task(
            engine._scan_worker_queues(), description="queue_scanner"
        )
        scanner_task.set_name("queue_scanner")
    elif engine.search_mode == "greedy_ilp":
        logger.info("enter greedy_ilp scan-request-queue")
        scanner_task = _schedule_task(
            engine._scan_request_queues(), description="queue_scanner"
        )
        scanner_task.set_name("queue_scanner")


async def process_queue():
    """Process tasks in the request queue."""
    processed = False
    global engine
    if engine.search_mode == "random" or engine.search_mode == "greedy_ilp" or engine.search_mode == "fifo":
        while True:
            try:
                """
                if not scheduler._queue and processed:
                    avg_latency = scheduler.get_average_latency()
                    logger.info(
                        f"[API Server] All tasks completed. Average latency: {avg_latency:.2f} seconds")
                    processed = False
                """

                priority, (task_id, input_config, engine_config) = await scheduler.get()

                _update_result(task_id, status="processing")
                processed = True

                logger.info(
                    f"[API Server] Processing task {task_id} (height={input_config.height}, width={input_config.width})"
                )

                _log_parallel_parameters(task_id, engine_config.parallel_config)

                # Record k (parallelism) for FIFO mode
                # For FIFO, k is the ulysses_degree from parallel_config
                if scheduler.strategy_name == "fifo":
                    k_value = engine_config.parallel_config.sp_config.ulysses_degree
                    with task_logs_lock:
                        if task_id in task_logs:
                            task_logs[task_id]["first_k"] = k_value
                        else:
                            # Check if this is a retry task
                            for orig_id, log_data in task_logs.items():
                                if log_data.get("second_task_id") == task_id:
                                    task_logs[orig_id]["second_k"] = k_value
                                    break

                # Record deadline and k_assigned from engine_config if available (for cascade strategies)
                if hasattr(engine_config, 'original_ddl') and engine_config.original_ddl:
                    with task_logs_lock:
                        if task_id in task_logs:
                            task_logs[task_id]["deadline"] = engine_config.original_ddl
                        else:
                            # Check if this is a retry task
                            for orig_id, log_data in task_logs.items():
                                if log_data.get("second_task_id") == task_id:
                                    task_logs[orig_id]["deadline"] = engine_config.original_ddl
                                    break
                
                if hasattr(engine_config, 'k_assigned') and engine_config.k_assigned:
                    with task_logs_lock:
                        if task_id in task_logs:
                            task_logs[task_id]["first_k"] = engine_config.k_assigned
                        else:
                            # Check if this is a retry task
                            for orig_id, log_data in task_logs.items():
                                if log_data.get("second_task_id") == task_id:
                                    task_logs[orig_id]["second_k"] = engine_config.k_assigned
                                    break

                # Generate image
                output_path = await generate_image(
                    input_config,
                    engine_config,
                    task_id=task_id,
                    search_mode=engine.search_mode,
                )
                _update_result(task_id, status="completed", output=output_path)

                # 对于所有需要并行的模式，后续处理都在后台进行，实现并行执行
                # 包括：random, greedy_ilp, fifo, cascade_small, cascade_large
                # 这样process_queue可以立即继续处理下一个任务，实现真正的并行
                _schedule_task(
                    process_task_after_generation(task_id, input_config, output_path, engine_config),
                    description=f"process_task_after_generation[{task_id}]"
                )

                logger.info(f"The remaining tasks left:{len(scheduler._queue)}")

            except asyncio.QueueEmpty:
                processed = False
                await asyncio.sleep(0.1)
            except Exception as e:
                logger.error(f"[API Server] Error processing task: {e}")
                traceback.print_exc()
                await asyncio.sleep(0.1)

    elif engine.search_mode == "efficient_ilp":
        while True:
            try:
                """
                if not scheduler._queue and processed:
                    avg_latency = scheduler.get_average_latency()
                    logger.info(
                        f"[API Server] All tasks completed. Average latency: {avg_latency:.2f} seconds")
                    processed = False
                """
                await engine.monitor.refresh()
                meta = engine.detect_meta()  # use monitoring results
                free = sum(1 for info in meta.values() if info["state"] != "busy")
                busy_machine_idle_time = [
                    info["estimated_idle_time"]
                    for info in meta.values()
                    if info["state"] == "busy"
                ]
                logger.debug(
                    f"free:{free}, len busy_machine is {len(busy_machine_idle_time)}, busy_machine_idle_time:{busy_machine_idle_time}"
                )
                busy_machine_idle_time = None
                (task_id, input_config, engine_config) = await scheduler.get(
                    free, busy_machine_idle_time
                )

                _update_result(task_id, status="processing")
                processed = True

                logger.info(
                    f"[API Server] Processing task {task_id} (height={input_config.height}, width={input_config.width})"
                )

                _log_parallel_parameters(task_id, engine_config.parallel_config)

                # Generate image
                logger.debug(
                    f"before enter await generate_image, parallel_config.ulysses_degree is {engine_config.parallel_config.ulysses_degree}"
                )
                output_path = await generate_image(
                    input_config,
                    copy.deepcopy(engine_config),
                    task_id=task_id,
                    search_mode=engine.search_mode,
                )
                _update_result(task_id, status="completed", output=output_path)

                # 从 executor_timing_logs 获取 executor 时间并更新 task_logs（确定性等待）
                await update_task_timing_from_executor(task_id, output_path)

                # 检查是否是重试任务（Better Model 不需要级联转发）
                is_retry_task = "_retry" in task_id

                # 打分并检查是否需要转发到更好的模型
                if output_path != "success":
                    logger.debug(f"[API Server] Starting scoring for task {task_id}")
                    score = await score_image_async(task_id, input_config.prompt, output_path)

                    # 更新分数到日志
                    if score is not None:
                        update_task_score(task_id, score)

                    # 检查是否需要转发到更大的模型
                    if (
                        score is not None
                        and score < 0.7
                        and engine.model_class_name in ["sd3", "sd3.5"]
                        and not is_retry_task
                    ):
                        logger.info(
                            f"[API Server] Task {task_id} score {score} < 0.7, forwarding to better model"
                        )
                        await forward_to_better_model(task_id, input_config, score, target_port=8001)
                    else:
                        # 任务完成，写入日志文件
                        finalize_and_write_task_log(task_id)
                        if is_retry_task:
                            logger.info(
                                f"[API Server] Task {task_id} is a retry task (Better Model), no further forwarding"
                            )
                        elif score is not None and score >= 0.7:
                            logger.info(
                                f"[API Server] Task {task_id} score {score} >= 0.7, no need to forward"
                            )
                        elif engine.model_class_name not in ["sd3", "sd3.5"]:
                            logger.debug(
                                f"[API Server] Task {task_id} model is not SD3/SD3.5, skipping forward check"
                            )
                else:
                    logger.debug(
                        f"[API Server] Skipping scoring for task {task_id} (no valid image path)"
                    )

                logger.info(f"The remaining tasks left:{len(scheduler._queue)}")

            except asyncio.QueueEmpty:
                processed = False
                await asyncio.sleep(0.1)
            except Exception as e:
                logger.error(f"[API Server] Error processing task: {e}")
                traceback.print_exc()
                await asyncio.sleep(0.1)

    elif (
        engine.search_mode == "multi_machine_efficient_ilp"
        or engine.search_mode == "greedy_splitk"
        or engine.search_mode == "cascade_small"
        or engine.search_mode == "cascade_large"
    ):
        while True:
            try:
                """
                if not scheduler._queue and processed:
                    avg_latency = scheduler.get_average_latency()
                    logger.info(
                        f"[API Server] All tasks completed. Average latency: {avg_latency:.2f} seconds")
                    processed = False
                """
                await engine.monitor.refresh()
                meta = engine.detect_meta()  # use monitoring results
                free = find_machine_ilde_num(meta)
                busy_machine_idle_time = None
                result = await scheduler.get(free, busy_machine_idle_time)
                
                # Handle different return formats based on scheduler strategy
                # FIFO strategy returns (priority, (task_id, input_config, engine_config))
                # Multi-machine strategies return (task_id, input_config, engine_config, machine_id)
                if len(result) == 2:
                    # FIFO strategy: result is (priority, (task_id, input_config, engine_config))
                    priority, task_tuple = result
                    task_id, input_config, engine_config = task_tuple
                    # Select machine with most free GPUs (default to machine 0 if free is empty)
                    if isinstance(free, list) and len(free) > 0:
                        machine_id = free.index(max(free)) if max(free) > 0 else 0
                    else:
                        machine_id = 0
                elif len(result) == 4:
                    # Multi-machine strategy: result is (task_id, input_config, engine_config, machine_id)
                    task_id, input_config, engine_config, machine_id = result
                else:
                    raise ValueError(f"Unexpected return value from scheduler.get(): {result}")

                _update_result(task_id, status="processing")
                processed = True

                logger.info(
                    f"[API Server] Processing task {task_id} (height={input_config.height}, width={input_config.width})"
                )

                _log_parallel_parameters(task_id, engine_config.parallel_config)

                # Record deadline and k_assigned from engine_config if available (for cascade strategies)
                if hasattr(engine_config, 'original_ddl') and engine_config.original_ddl:
                    with task_logs_lock:
                        if task_id in task_logs:
                            task_logs[task_id]["deadline"] = engine_config.original_ddl
                        else:
                            # Check if this is a retry task
                            for orig_id, log_data in task_logs.items():
                                if log_data.get("second_task_id") == task_id:
                                    task_logs[orig_id]["deadline"] = engine_config.original_ddl
                                    break
                
                if hasattr(engine_config, 'k_assigned') and engine_config.k_assigned:
                    with task_logs_lock:
                        if task_id in task_logs:
                            task_logs[task_id]["first_k"] = engine_config.k_assigned
                        else:
                            # Check if this is a retry task
                            for orig_id, log_data in task_logs.items():
                                if log_data.get("second_task_id") == task_id:
                                    task_logs[orig_id]["second_k"] = engine_config.k_assigned
                                    break

                # Generate image
                logger.debug(
                    f"before enter await generate_image, parallel_config.ulysses_degree is {engine_config.parallel_config.ulysses_degree}"
                )
                output_path = await generate_image(
                    input_config,
                    copy.deepcopy(engine_config),
                    task_id=task_id,
                    search_mode=engine.search_mode,
                    machine_id=machine_id,
                )
                _update_result(task_id, status="completed", output=output_path)

                # 对于cascade模式，所有后续处理都在后台进行，实现并行执行
                if engine.search_mode in ["cascade_small", "cascade_large"]:
                    # 创建后台任务来处理所有后续逻辑（文件查找、打分、转发等）
                    _schedule_task(
                        process_task_after_generation(task_id, input_config, output_path, engine_config),
                        description=f"process_task_after_generation[{task_id}]"
                    )
                else:
                    # 对于其他模式（multi_machine_efficient_ilp, greedy_splitk），使用原有逻辑
                    await update_task_timing_from_executor(task_id, output_path)
                    is_retry_task = "_retry" in task_id
                    if output_path != "success":
                        logger.debug(f"[API Server] Starting scoring for task {task_id}")
                        score = await score_image_async(task_id, input_config.prompt, output_path)
                        if score is not None:
                            update_task_score(task_id, score)
                        if (
                            score is not None
                            and score < 0.7
                            and engine.model_class_name in ["sd3", "sd3.5"]
                            and not is_retry_task
                        ):
                            logger.info(
                                f"[API Server] Task {task_id} score {score} < 0.7, forwarding to better model"
                            )
                            task_original_ddl = getattr(engine_config, 'original_ddl', None)
                            if task_original_ddl is None:
                                with task_logs_lock:
                                    if task_id in task_logs and "deadline" in task_logs[task_id]:
                                        task_original_ddl = task_logs[task_id]["deadline"]
                            await forward_to_better_model(
                                task_id, input_config, score, target_port=8001,
                                original_ddl=task_original_ddl
                            )
                        else:
                            finalize_and_write_task_log(task_id)
                    else:
                        logger.debug(
                            f"[API Server] Skipping scoring for task {task_id} (no valid image path)"
                        )

                logger.info(f"The remaining tasks left:{len(scheduler._queue)}")

            except asyncio.QueueEmpty:
                processed = False
                await asyncio.sleep(0.1)
            except Exception as e:
                logger.error(f"[API Server] Error processing task: {e}")
                traceback.print_exc()
                await asyncio.sleep(0.1)
    elif engine.search_mode == "fix":
        while True:
            try:
                if not scheduler._queue and processed:
                    avg_latency = scheduler.get_average_latency()
                    logger.info(
                        f"[API Server] All tasks completed. Average latency: {avg_latency:.2f} seconds"
                    )
                    processed = False

                (
                    priority,
                    (task_id, input_config, engine_config, future, worker_ids),
                ) = await scheduler.get()
                # engine_config is potentially modified by the scheduler.
                # Create a deep copy to ensure a fresh object is passed via Ray,
                # mitigating issues if Ray's serialization doesn't handle the mutated object as expected.

                _update_result(task_id, status="processing")
                processed = True

                logger.info(
                    "[API Server] Task %s worker_ids=%s",
                    task_id,
                    worker_ids,
                )
                _log_parallel_parameters(task_id, engine_config.parallel_config)

                logger.info(
                    f"[API Server] Processing task {task_id} (height={input_config.height}, width={input_config.width})"
                )

                output_path = await generate_image(
                    input_config,
                    engine_config,
                    search_mode="fix",
                    worker_ids=worker_ids,
                    future=future,
                    task_id=task_id,
                )
                _update_result(task_id, status="completed", output=output_path)

                # 从 executor_timing_logs 获取 executor 时间并更新 task_logs
                await update_task_timing_from_executor(task_id, output_path)

                # 检查是否是重试任务
                is_retry_task = "_retry" in task_id

                # 打分并检查是否需要转发到更好的模型
                if output_path != "success":
                    logger.debug(f"[API Server] Starting scoring for task {task_id}")
                    score = await score_image_async(task_id, input_config.prompt, output_path)

                    if score is not None:
                        update_task_score(task_id, score)

                    # 添加调试日志
                    logger.debug(
                        f"[API Server] Task {task_id} - Score check: score={score}, "
                        f"model_class_name={engine.model_class_name}, "
                        f"is_retry_task={is_retry_task}, "
                        f"should_forward={score is not None and score < 0.7 and engine.model_class_name in ['sd3', 'sd3.5'] and not is_retry_task}"
                    )
                    
                    if (
                        score is not None
                        and score < 0.7
                        and engine.model_class_name in ["sd3", "sd3.5"]
                        and not is_retry_task
                    ):
                        logger.info(
                            f"[API Server] Task {task_id} score {score} < 0.7, forwarding to better model"
                        )
                        await forward_to_better_model(task_id, input_config, score, target_port=8001)
                    else:
                        finalize_and_write_task_log(task_id)
                        if is_retry_task:
                            logger.info(
                                f"[API Server] Task {task_id} is a retry task (Better Model), no further forwarding"
                            )
                        elif score is not None and score >= 0.7:
                            logger.info(
                                f"[API Server] Task {task_id} score {score} >= 0.7, no need to forward"
                            )
                        elif engine.model_class_name not in ["sd3", "sd3.5"]:
                            logger.warning(
                                f"[API Server] Task {task_id} model is not SD3/SD3.5 (model_class_name={engine.model_class_name}), skipping forward check"
                            )
                        elif score is None:
                            logger.warning(
                                f"[API Server] Task {task_id} score is None, cannot forward"
                            )
                        else:
                            logger.warning(
                                f"[API Server] Task {task_id} score {score} < 0.7 but not forwarding (unknown reason)"
                            )
                else:
                    logger.debug(
                        f"[API Server] Skipping scoring for task {task_id} (no valid image path)"
                    )

                logger.info(f"The remaining tasks left:{len(scheduler._queue)}")
            except asyncio.QueueEmpty:
                processed = False
                await asyncio.sleep(0.1)
            except Exception as e:
                logger.error(f"[API Server] Error processing task: {e}")
                await asyncio.sleep(0.1)
    else:
        raise ValueError(f"Invalid search mode: {engine.search_mode}")


@app.get("/")
async def root():
    return {"message": "API is running. Please use the defined endpoints."}


@app.get("/health")
async def health() -> Response:
    """Health check."""
    return Response(status_code=200)


@app.get("/queue_status")
async def queue_status():
    """
    Return queue status for cascade scheduling.
    Used by small model server to estimate large model wait time.
    
    Returns:
        - queue_tasks: List of {t_dict, k_bar_time} for tasks in queue
        - running_tasks: List of {t_dict, k_bar_time, k_assigned} for running tasks
        - m_L: Number of GPUs for this server
    """
    k_bar = 1  # Default parallelism for estimation
    
    queue_info = []
    for task in scheduler._queue:
        t_dict = task.get("t", {})
        k_bar_time = t_dict.get(k_bar, t_dict.get(1, 1.0))
        queue_info.append({"k_bar_time": k_bar_time})
    
    running_info = []
    running_tasks = scheduler.get_running_tasks()
    for task in running_tasks:
        t_dict = task.get("t", {})
        k_bar_time = t_dict.get(k_bar, t_dict.get(1, 1.0))
        k_assigned = task.get("k_assigned", 1)
        running_info.append({"k_bar_time": k_bar_time, "k_assigned": k_assigned})
    
    # Get m_L from CUDA_VISIBLE_DEVICES
    cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if cuda_visible.strip():
        m_L = len(cuda_visible.split(","))
    else:
        m_L = 8
    
    return JSONResponse({
        "queue_tasks": queue_info,
        "running_tasks": running_info,
        "m_L": m_L,
    })


def find_least_busy_machine(
    detect_meta: dict, constrained_worker_ids: list[int] = None
) -> int:
    from collections import defaultdict

    machine_workers = defaultdict(list)

    # allocate workers that meet the constraints to the corresponding machine

    for worker_id, info in detect_meta.items():
        num = int(worker_id.replace("Worker", ""))

        if constrained_worker_ids is not None and num not in constrained_worker_ids:
            continue

        machine_id = num // 8
        machine_workers[machine_id].append(info["state"])

    if not machine_workers:
        raise ValueError("No valid workers found in constrained_worker_ids.")

    # count the number of busy workers in each machine
    busy_counts = {}
    for machine_id, states in machine_workers.items():
        busy_count = sum(1 for state in states if state == "busy")
        busy_counts[machine_id] = busy_count

    # find the machine with the least busy workers; if tied, choose the one with the highest ID
    logger.debug(f"busy_counts: {busy_counts}")
    min_busy = min(busy_counts.values())
    candidate_machines = [
        mid for mid, count in busy_counts.items() if count == min_busy
    ]
    return max(candidate_machines)


@app.post("/generate")
async def generate(request: Request):
    """Generate image for the request."""
    request_dict = await request.json()
    logger.info("enter generate")
    req_id = request_dict.get("req_id", None)
    prompt = request_dict.get("prompt")
    negative_prompt = request_dict.get("negative_prompt", "")
    height = request_dict.get("height", 1024)
    width = request_dict.get("width", 1024)
    num_frames = request_dict.get("num_frames", 0)
    num_inference_steps = request_dict.get("num_inference_steps", 20)
    seed = request_dict.get("seed", 42)
    original_task_id = request_dict.get("original_task_id", None)
    is_retry = request_dict.get("is_retry", False)
    # 原始任务的时间和分数信息（从转发请求中获取）
    original_arrival_time = request_dict.get("original_arrival_time", None)
    original_first_start = request_dict.get("original_first_start", None)
    original_first_end = request_dict.get("original_first_end", None)
    original_first_score = request_dict.get("original_first_score", None)
    original_first_k = request_dict.get("original_first_k", None)
    # 原始deadline (用于cascade_large调度保持SLO一致性)
    original_ddl = request_dict.get("original_ddl", None)

    # Generate unique task ID
    task_id = f"task-{req_id}_{width}x{height}"
    global_profiler.start(task_id, request_dict.copy())

    # Initialize task log
    arrival_time = time.time()
    with task_logs_lock:
        if is_retry and original_task_id:
            # 这是重试任务，使用原始task_id，并保存从 8000 端口传递过来的信息
            task_logs[original_task_id] = {
                "prompt": prompt,
                "arrival_time": original_arrival_time if original_arrival_time else "N/A",
                "deadline": original_ddl if original_ddl else "N/A",  # Use original deadline
                "first_start": original_first_start if original_first_start else "N/A",
                "first_end": original_first_end if original_first_end else "N/A",
                "first_score": original_first_score if original_first_score else "N/A",
                "first_k": original_first_k if original_first_k is not None else "N/A",
                "retry": True,
                "second_arrival": arrival_time,
                "second_task_id": task_id,
            }
        else:
            # 新任务
            task_logs[task_id] = {
                "prompt": prompt,
                "arrival_time": arrival_time,
                "retry": False,
            }
    # Get number of visible GPUs from environment
    cuda_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if cuda_visible_devices.strip() == "":
        num_visible_gpus = 8  # fallback to 1 if not set
    else:
        num_visible_gpus = len(cuda_visible_devices.split(","))

    # Check if we should use cascade parallelism data (for FIFO comparison)
    use_cascade_parallelism = (scheduler.strategy_name == "fifo")
    
    # The parallelism parameter is automatically determined based on the input size.
    (
        data_parallel_degree,
        use_cfg_parallel,
        ulysses_degree,
        ring_degree,
        tensor_parallel_degree,
        pipefusion_parallel_degree,
        text_encoder_tensor_parallel_degree,
    ) = determine_parallel_degrees(
        height,
        width,
        num_frames,
        num_visible_gpus,
        engine.engine_config.runtime_config.use_parallel_text_encoder,
        use_cascade_parallelism,
    )
    logger.debug(
        f"The parallel degree is determined as: data_parallel_degree={data_parallel_degree}, use_cfg_parallel={use_cfg_parallel}, ulysses_degree={ulysses_degree}, ring_degree={ring_degree}, tensor_parallel_degree={tensor_parallel_degree}, pipefusion_parallel_degree={pipefusion_parallel_degree}"
    )
    if engine.use_disaggregated_encode_decode:
        random_machine_id = random.randrange(0, engine.engine_config.machine_num)
    else:
        random_machine_id = random.randrange(0, engine.engine_config.machine_num)

    machine_id = find_least_busy_machine(
        engine.detect_meta(), engine.diffusion_worker_ids
    )
    engine_config, input_config = create_new_config(
        old_engine_config=engine.engine_config,
        data_parallel_degree=data_parallel_degree,
        use_cfg_parallel=use_cfg_parallel,
        ulysses_degree=ulysses_degree,
        ring_degree=ring_degree,
        tensor_parallel_degree=tensor_parallel_degree,
        pipefusion_parallel_degree=pipefusion_parallel_degree,
        use_parallel_text_encoder=engine.engine_config.runtime_config.use_parallel_text_encoder,
        text_encoder_tensor_parallel_degree=text_encoder_tensor_parallel_degree,
        prompt=prompt,
        negative_prompt=negative_prompt,
        height=height,
        width=width,
        num_frames=num_frames,
        num_inference_steps=num_inference_steps,
        seed=seed,
        task_id=task_id,
        machine_id=machine_id,
    )

    # Add request to the queue
    scheduler.record_start_time(task_id)
    priority = (
        (height * width) // (16 * 16) * (num_frames - 1) // 4
        if num_frames > 1
        else (height * width) // (16 * 16)
    )
    start_time = time.time()
    
    # Calculate deadline for FIFO mode (same method as cascade)
    if scheduler.strategy_name == "fifo":
        # Get performance data for deadline calculation
        model_name = engine.model_class_name
        profile_key = make_profile_key(input_config)
        t_dict = engine.model_profiler.get_performance_data(model_name, profile_key)
        t_dict = {k: v * input_config.num_inference_steps for k, v in t_dict.items()}
        
        # Import estimate_ddl from scheduler
        from hetu_dit.core.request_manager.scheduler import estimate_ddl
        ddl_rel_sec = estimate_ddl(t_dict, input_config.height, input_config.width)
        # Use arrival_time for deadline calculation (consistent with cascade and preload_tasks)
        ddl_abs = int(arrival_time + ddl_rel_sec)
        
        # Store deadline in task_logs
        # For retry tasks, deadline should already be set from original task
        with task_logs_lock:
            # Check both task_id and original_task_id (for retry tasks)
            log_key = original_task_id if (is_retry and original_task_id) else task_id
            if log_key in task_logs:
                # Only set deadline if not already set (preserve original deadline for retry tasks)
                if "deadline" not in task_logs[log_key] or task_logs[log_key]["deadline"] == "N/A":
                    task_logs[log_key]["deadline"] = ddl_abs
    
    if (
        engine.search_mode == "efficient_ilp"
        or engine.search_mode == "multi_machine_efficient_ilp"
        or engine.search_mode == "greedy_splitk"
        or engine.search_mode == "cascade_small"
        or engine.search_mode == "cascade_large"
    ):
        model_name = engine.model_class_name
        profile_key = make_profile_key(input_config)
        t_dict = engine.model_profiler.get_performance_data(model_name, profile_key)
        t_dict = {k: v * input_config.num_inference_steps for k, v in t_dict.items()}
        # For cascade_large, pass original_ddl to maintain SLO consistency
        if engine.search_mode == "cascade_large" and original_ddl is not None:
            await scheduler.put(priority, (task_id, input_config, engine_config), t_dict, original_ddl=original_ddl)
        else:
            await scheduler.put(priority, (task_id, input_config, engine_config), t_dict)
    else:
        await scheduler.put(priority, (task_id, input_config, engine_config))
    results_store[task_id] = {"status": "queued"}

    return JSONResponse(
        {
            "message": "Request queued",
            "task_id": task_id,
            "status_url": f"/status/{task_id}",
        },
        status_code=202,
    )


@app.post("/preload_tasks")
async def preload_tasks(request: Request):
    """
    预加载批量任务到调度队列
    所有任务已预先生成，每个任务带有到达时间
    """
    request_dict = await request.json()
    tasks = request_dict.get("tasks", [])
    
    if not tasks:
        return JSONResponse(
            {"error": "No tasks provided"},
            status_code=400,
        )
    
    logger.info(f"[Preload] Received {len(tasks)} tasks to preload")
    
    # Get number of visible GPUs from environment
    cuda_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if cuda_visible_devices.strip() == "":
        num_visible_gpus = 8
    else:
        num_visible_gpus = len(cuda_visible_devices.split(","))
    
    loaded_tasks = []
    failed_tasks = []
    
    for task_data in tasks:
        try:
            req_id = task_data.get("req_id", None)
            arrival_time = task_data.get("arrival_time")  # 任务的到达时间戳
            prompt = task_data.get("prompt")
            negative_prompt = task_data.get("negative_prompt", "")
            height = task_data.get("height", 1024)
            width = task_data.get("width", 1024)
            num_frames = task_data.get("num_frames", 0)
            num_inference_steps = task_data.get("num_inference_steps", 20)
            seed = task_data.get("seed", 42)
            
            # Generate unique task ID
            task_id = f"task-{req_id}_{width}x{height}"
            global_profiler.start(task_id, task_data.copy())
            
            # Initialize task log with arrival time
            with task_logs_lock:
                task_logs[task_id] = {
                    "prompt": prompt,
                    "arrival_time": arrival_time,  # 使用预设的到达时间
                    "retry": False,
                }
            
            # Check if we should use cascade parallelism data (for FIFO comparison)
            use_cascade_parallelism = (scheduler.strategy_name == "fifo")
            
            # Determine parallel degrees
            (
                data_parallel_degree,
                use_cfg_parallel,
                ulysses_degree,
                ring_degree,
                tensor_parallel_degree,
                pipefusion_parallel_degree,
                text_encoder_tensor_parallel_degree,
            ) = determine_parallel_degrees(
                height,
                width,
                num_frames,
                num_visible_gpus,
                engine.engine_config.runtime_config.use_parallel_text_encoder,
                use_cascade_parallelism,
            )
            
            if engine.use_disaggregated_encode_decode:
                random_machine_id = random.randrange(0, engine.engine_config.machine_num)
            else:
                random_machine_id = random.randrange(0, engine.engine_config.machine_num)
            
            machine_id = find_least_busy_machine(
                engine.detect_meta(), engine.diffusion_worker_ids
            )
            
            # Create configs
            engine_config, input_config = create_new_config(
                old_engine_config=engine.engine_config,
                data_parallel_degree=data_parallel_degree,
                use_cfg_parallel=use_cfg_parallel,
                ulysses_degree=ulysses_degree,
                ring_degree=ring_degree,
                tensor_parallel_degree=tensor_parallel_degree,
                pipefusion_parallel_degree=pipefusion_parallel_degree,
                use_parallel_text_encoder=engine.engine_config.runtime_config.use_parallel_text_encoder,
                text_encoder_tensor_parallel_degree=text_encoder_tensor_parallel_degree,
                prompt=prompt,
                negative_prompt=negative_prompt,
                height=height,
                width=width,
                num_frames=num_frames,
                num_inference_steps=num_inference_steps,
                seed=seed,
                task_id=task_id,
                machine_id=machine_id,
            )
            
            # Add request to the queue with arrival time
            scheduler.record_start_time(task_id, arrival_time=arrival_time)  # 传递到达时间
            priority = (
                (height * width) // (16 * 16) * (num_frames - 1) // 4
                if num_frames > 1
                else (height * width) // (16 * 16)
            )
            
            # Calculate deadline for FIFO mode (same method as cascade)
            if scheduler.strategy_name == "fifo":
                # Get performance data for deadline calculation
                model_name = engine.model_class_name
                profile_key = make_profile_key(input_config)
                t_dict = engine.model_profiler.get_performance_data(model_name, profile_key)
                t_dict = {k: v * input_config.num_inference_steps for k, v in t_dict.items()}
                
                # Import estimate_ddl from scheduler
                from hetu_dit.core.request_manager.scheduler import estimate_ddl
                ddl_rel_sec = estimate_ddl(t_dict, input_config.height, input_config.width)
                # Use arrival_time for deadline calculation (consistent with cascade)
                ddl_abs = int(arrival_time + ddl_rel_sec)
                
                # Store deadline in task_logs
                with task_logs_lock:
                    if task_id in task_logs:
                        task_logs[task_id]["deadline"] = ddl_abs
            
            if (
                engine.search_mode == "efficient_ilp"
                or engine.search_mode == "multi_machine_efficient_ilp"
                or engine.search_mode == "greedy_splitk"
                or engine.search_mode == "cascade_small"
                or engine.search_mode == "cascade_large"
            ):
                model_name = engine.model_class_name
                profile_key = make_profile_key(input_config)
                t_dict = engine.model_profiler.get_performance_data(model_name, profile_key)
                t_dict = {k: v * input_config.num_inference_steps for k, v in t_dict.items()}
                await scheduler.put(priority, (task_id, input_config, engine_config), t_dict)
            else:
                await scheduler.put(priority, (task_id, input_config, engine_config))
            
            results_store[task_id] = {"status": "queued"}
            loaded_tasks.append(task_id)
            
            logger.debug(f"[Preload] Task {task_id} queued, arrival_time={arrival_time}")
            
        except Exception as e:
            logger.error(f"[Preload] Failed to load task {req_id}: {e}")
            failed_tasks.append({"req_id": req_id, "error": str(e)})
    
    logger.info(f"[Preload] Successfully loaded {len(loaded_tasks)} tasks, {len(failed_tasks)} failed")
    
    return JSONResponse(
        {
            "message": f"Successfully loaded {len(loaded_tasks)} tasks",
            "loaded_tasks": loaded_tasks,
            "failed_tasks": failed_tasks,
            "total": len(tasks),
        },
        status_code=200,
    )


total_request = 0


@app.post("/generate_with_workers")
async def generate_with_workers(request: Request):
    """Generate image for the request."""
    global total_request
    request_dict = await request.json()

    # Extract parameters from request
    req_id = request_dict.get("req_id", None)
    prompt = request_dict.get("prompt")
    negative_prompt = request_dict.get("negative_prompt", "")
    height = request_dict.get("height", 1024)
    width = request_dict.get("width", 1024)
    num_frames = request_dict.get("num_frames", 0)
    num_inference_steps = request_dict.get("num_inference_steps", 20)
    seed = request_dict.get("seed", 42)

    # Generate unique task ID
    task_id = f"task-{req_id}_{width}x{height}"
    # Get number of visible GPUs from environment
    cuda_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if cuda_visible_devices.strip() == "":
        num_visible_gpus = 8  # fallback to 1 if not set
    else:
        num_visible_gpus = len(cuda_visible_devices.split(","))

    # The parallelism parameter is automatically determined based on the input size.
    (
        data_parallel_degree,
        use_cfg_parallel,
        ulysses_degree,
        ring_degree,
        tensor_parallel_degree,
        pipefusion_parallel_degree,
        text_encoder_tensor_parallel_degree,
        worker_ids,
    ) = determine_parallel_degrees_with_worker_ids(
        height,
        width,
        num_frames,
        num_visible_gpus,
        total_request,
        engine.engine_config.runtime_config.use_parallel_text_encoder,
    )
    logger.debug(
        f"The parallel degree is determined as: data_parallel_degree={data_parallel_degree}, use_cfg_parallel={use_cfg_parallel}, ulysses_degree={ulysses_degree}, ring_degree={ring_degree}, tensor_parallel_degree={tensor_parallel_degree}, pipefusion_parallel_degree={pipefusion_parallel_degree}"
    )

    # Create new engine_config and input_config based on input size and parallelism parameters
    engine_config, input_config = create_new_config(
        old_engine_config=engine.engine_config,
        data_parallel_degree=data_parallel_degree,
        use_cfg_parallel=use_cfg_parallel,
        ulysses_degree=ulysses_degree,
        ring_degree=ring_degree,
        tensor_parallel_degree=tensor_parallel_degree,
        pipefusion_parallel_degree=pipefusion_parallel_degree,
        use_parallel_text_encoder=engine.engine_config.runtime_config.use_parallel_text_encoder,
        text_encoder_tensor_parallel_degree=text_encoder_tensor_parallel_degree,
        prompt=prompt,
        negative_prompt=negative_prompt,
        height=height,
        width=width,
        num_frames=num_frames,
        num_inference_steps=num_inference_steps,
        seed=seed,
        task_id=task_id,
    )

    # Queue the request and get future
    future = asyncio.Future()
    logger.debug(f"worker_ids = {worker_ids}")
    priority = (
        (height * width) // (16 * 16) * (num_frames - 1) // 4
        if num_frames > 1
        else (height * width) // (16 * 16)
    )
    await scheduler.put(
        priority, (task_id, input_config, engine_config, future, worker_ids)
    )
    total_request += 1
    results_store[task_id] = {"status": "queued"}
    try:
        result = await future
        results_store[task_id] = result
        return {"request_id": task_id, "status": "completed"}
    except Exception as e:
        logger.error(f"Error processing request {task_id}: {str(e)}")
        return {"request_id": task_id, "status": "error", "message": str(e)}


async def generate_image(
    input_config: InputConfig,
    engine_config: EngineConfig,
    search_mode="random",
    worker_ids=None,
    future=None,
    task_id=None,
    machine_id=None,
) -> str:
    """Generate an image using the engine."""
    logger.debug(
        f"Starting image generation for prompt: {input_config.prompt}, height = {input_config.height}, width = {input_config.width}"
    )
    torch.cuda.empty_cache()

    # Run the engine
    if search_mode == "random" and engine.use_disaggregated_encode_decode:
        logger.debug("before run_task_disaggregated generate_image")
        await engine.run_task_disaggregated(
            input_config=input_config, engine_config=engine_config, task_id=task_id
        )
    elif search_mode == "random" and engine.stage_level:
        logger.debug("enter random stage_level")
        await engine.run_task_downscale_vae(
            input_config=input_config, engine_config=engine_config, task_id=task_id
        )
    elif (
        search_mode == "random"
        and not engine.stage_level
        and not engine.use_disaggregated_encode_decode
    ):
        logger.debug("enter random ")
        await engine.run_task(
            input_config=input_config, engine_config=engine_config, task_id=task_id
        )
    elif (
        search_mode == "greedy_ilp"
        and not engine.stage_level
        and not engine.use_disaggregated_encode_decode
    ):
        logger.debug("enter greedy_ilp")
        await engine.add_task_greedy_ilp(input_config, engine_config, task_id=task_id)
    elif (
        search_mode == "efficient_ilp"
        and not engine.stage_level
        and not engine.use_disaggregated_encode_decode
    ):
        logger.debug(
            f"enter efficient_ilp, engine_config.ulysses_degree = {engine_config.parallel_config.ulysses_degree}"
        )
        await engine.run_task(
            input_config=input_config, engine_config=engine_config, task_id=task_id
        )
    elif search_mode == "efficient_ilp" and engine.stage_level:
        logger.debug(
            f"enter efficient_ilp, stage_level, engine_config.ulysses_degree = {engine_config.parallel_config.ulysses_degree}"
        )
        await engine.run_task_downscale_vae(
            input_config=input_config, engine_config=engine_config, task_id=task_id
        )
    elif (
        search_mode == "multi_machine_efficient_ilp"
        and not engine.stage_level
        and not engine.use_disaggregated_encode_decode
    ):
        logger.debug(
            f"enter multi_machine_efficient_ilp, engine_config.ulysses_degree = {engine_config.parallel_config.ulysses_degree}"
        )
        await engine.run_task(
            input_config=input_config,
            engine_config=engine_config,
            task_id=task_id,
            machine_id=machine_id,
        )
    elif search_mode == "multi_machine_efficient_ilp" and engine.stage_level:
        logger.debug(
            f"enter multi_machine_efficient_ilp, stage_level, engine_config.ulysses_degree = {engine_config.parallel_config.ulysses_degree}"
        )
        await engine.run_task_downscale_vae(
            input_config=input_config,
            engine_config=engine_config,
            task_id=task_id,
            machine_id=machine_id,
        )
    elif (
        search_mode == "greedy_splitk"
        and not engine.stage_level
        and not engine.use_disaggregated_encode_decode
    ):
        logger.debug(
            f"enter greedy_splitk, engine_config.ulysses_degree = {engine_config.parallel_config.ulysses_degree}"
        )
        await engine.run_task(
            input_config=input_config,
            engine_config=engine_config,
            task_id=task_id,
            machine_id=machine_id,
        )
    elif search_mode == "greedy_splitk" and engine.stage_level:
        logger.debug(
            f"enter greedy_splitk, stage_level, engine_config.ulysses_degree = {engine_config.parallel_config.ulysses_degree}"
        )
        await engine.run_task_downscale_vae(
            input_config=input_config,
            engine_config=engine_config,
            task_id=task_id,
            machine_id=machine_id,
        )
    elif (
        search_mode == "cascade_small"
        and not engine.stage_level
        and not engine.use_disaggregated_encode_decode
    ):
        logger.debug(
            f"enter cascade_small, engine_config.ulysses_degree = {engine_config.parallel_config.ulysses_degree}"
        )
        await engine.run_task(
            input_config=input_config,
            engine_config=engine_config,
            task_id=task_id,
            machine_id=machine_id,
        )
    elif search_mode == "cascade_small" and engine.stage_level:
        logger.debug(
            f"enter cascade_small, stage_level, engine_config.ulysses_degree = {engine_config.parallel_config.ulysses_degree}"
        )
        await engine.run_task_downscale_vae(
            input_config=input_config,
            engine_config=engine_config,
            task_id=task_id,
            machine_id=machine_id,
        )
    elif (
        search_mode == "cascade_large"
        and not engine.stage_level
        and not engine.use_disaggregated_encode_decode
    ):
        logger.debug(
            f"enter cascade_large, engine_config.ulysses_degree = {engine_config.parallel_config.ulysses_degree}"
        )
        await engine.run_task(
            input_config=input_config,
            engine_config=engine_config,
            task_id=task_id,
            machine_id=machine_id,
        )
    elif search_mode == "cascade_large" and engine.stage_level:
        logger.debug(
            f"enter cascade_large, stage_level, engine_config.ulysses_degree = {engine_config.parallel_config.ulysses_degree}"
        )
        await engine.run_task_downscale_vae(
            input_config=input_config,
            engine_config=engine_config,
            task_id=task_id,
            machine_id=machine_id,
        )
    elif search_mode == "fix":
        logger.debug("enter fix")
        logger.debug(f"in generate_image worker_ids = {worker_ids}")
        result = await engine.add_task(
            worker_ids, input_config, engine_config, task_id=task_id
        )
        logger.info("Request completed")
        future.set_result(result)

    # Worker 保存的文件名格式是: stable_diffusion_3_result_{task_id}.png
    # 使用 glob 模式匹配来查找文件，因为文件名可能包含不同的格式
    
    # 构造可能的文件名模式（支持多种格式）
    # task_id 可能是 "task-0_256x256" 格式，需要匹配包含 task_id 的文件
    filename_patterns = [
        f"stable_diffusion_3_result_{task_id}.png",  # Worker 实际保存的格式
        f"stable_diffusion_3_result_*{task_id}*.png",  # 带其他信息的格式（使用通配符）
        f"*stable_diffusion_3_result*{task_id}*.png",  # 更宽松的匹配
    ]
    
    # 尝试多个可能的搜索目录（使用绝对路径）
    current_dir = os.getcwd()
    api_server_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(api_server_dir))
    
    search_dirs = [
        os.path.join(current_dir, "results"),  # 当前工作目录
        os.path.join(project_root, "scripts", "results"),  # scripts/results 目录
        os.path.join(project_root, "results"),  # 项目根目录下的 results
        os.path.join(current_dir, "results"),  # 再次检查当前目录（绝对路径）
    ]
    
    # 去重并确保目录存在（如果目录不存在，尝试创建或跳过）
    filtered_dirs = []
    for d in search_dirs:
        abs_d = os.path.abspath(d)
        if os.path.exists(abs_d) or os.path.exists(os.path.dirname(abs_d)):
            filtered_dirs.append(abs_d)
    search_dirs = list(set(filtered_dirs))
    
    logger.debug(
        f"[generate_image] Task {task_id} - Checking for image in possible locations..."
    )
    logger.debug(f"[generate_image] Task {task_id} - Current working directory: {current_dir}")
    logger.debug(f"[generate_image] Task {task_id} - Search directories: {search_dirs}")
    logger.debug(f"[generate_image] Task {task_id} - Filename patterns: {filename_patterns}")

    # 对于FIFO和cascade模式，快速检查一次文件，不阻塞等待，以实现并行执行
    if search_mode in ["fifo", "cascade_small", "cascade_large"]:
        # 快速检查一次，如果找不到就立即返回"success"，让后续逻辑在后台处理
        for search_dir in search_dirs:
            if not os.path.exists(search_dir):
                continue
            for pattern in filename_patterns:
                search_pattern = os.path.join(search_dir, pattern)
                try:
                    matching_files = glob.glob(search_pattern)
                    for image_path in matching_files:
                        if os.path.exists(image_path):
                            if await verify_image_integrity(image_path, task_id):
                                logger.info(
                                    f"[generate_image] Task {task_id} - Image file found immediately: {image_path}"
                                )
                                return image_path
                except Exception as e:
                    logger.debug(
                        f"[generate_image] Task {task_id} - Error searching pattern {search_pattern}: {e}"
                    )
        # 文件还未生成，立即返回"success"，不阻塞
        logger.debug(
            f"[generate_image] Task {task_id} - Image file not ready yet, returning 'success' for parallel execution"
        )
        return "success"

    # 对于其他模式，保持原有的等待逻辑
    # 等待图片文件生成（最多等待10秒，每0.2秒检查一次）
    max_wait_time = 10
    wait_interval = 0.2
    total_waited = 0

    while total_waited < max_wait_time:
        for search_dir in search_dirs:
            if not os.path.exists(search_dir):
                continue
                
            for pattern in filename_patterns:
                # 使用 glob 查找匹配的文件
                search_pattern = os.path.join(search_dir, pattern)
                try:
                    matching_files = glob.glob(search_pattern)
                    logger.debug(
                        f"[generate_image] Task {task_id} - Pattern {search_pattern} matched {len(matching_files)} files"
                    )
                    
                    for image_path in matching_files:
                        if os.path.exists(image_path):
                            logger.debug(
                                f"[generate_image] Task {task_id} - Found potential image file: {image_path}"
                            )
                            # 验证图片文件完整性
                            if await verify_image_integrity(image_path, task_id):
                                logger.info(
                                    f"[generate_image] Task {task_id} - Image file verified and ready: {image_path}"
                                )
                                return image_path
                            else:
                                logger.debug(
                                    f"[generate_image] Task {task_id} - Image file found but not ready, waiting..."
                                )
                except Exception as e:
                    logger.debug(
                        f"[generate_image] Task {task_id} - Error searching pattern {search_pattern}: {e}"
                    )

        await asyncio.sleep(wait_interval)
        total_waited += wait_interval

    # 如果文件不存在，尝试最后一次查找（可能文件刚生成）
    logger.debug(f"[generate_image] Task {task_id} - Final check for image file...")
    for search_dir in search_dirs:
        if not os.path.exists(search_dir):
            continue
        # 列出所有可能的文件
        try:
            all_files = os.listdir(search_dir)
            logger.debug(
                f"[generate_image] Task {task_id} - Files in {search_dir}: {all_files[:10]}"  # 只显示前10个
            )
            # 查找包含 task_id 的文件
            for filename in all_files:
                if task_id in filename and filename.endswith('.png') and 'stable_diffusion_3_result' in filename:
                    image_path = os.path.join(search_dir, filename)
                    if os.path.exists(image_path):
                        logger.info(
                            f"[generate_image] Task {task_id} - Found image file (final check): {image_path}"
                        )
                        return image_path
        except Exception as e:
            logger.debug(f"[generate_image] Task {task_id} - Error listing directory {search_dir}: {e}")

    # 如果文件不存在，返回 "success" 表示任务完成但没有具体路径
    logger.warning(
        f"[generate_image] Task {task_id} - Image file not found after {max_wait_time}s"
    )
    logger.debug(f"[generate_image] Task {task_id} - Searched in directories: {search_dirs}")
    logger.debug(f"[generate_image] Task {task_id} - Searched for patterns: {filename_patterns}")
    return "success"


async def process_task_after_generation(
    task_id: str,
    input_config: InputConfig,
    output_path: str,
    engine_config: EngineConfig,
):
    """在后台处理任务生成后的所有逻辑（文件查找、打分、转发等）
    
    这个函数在后台运行，不阻塞process_queue，从而实现并行执行。
    
    Args:
        task_id: 任务ID
        input_config: 输入配置
        output_path: generate_image返回的路径（可能是"success"）
        engine_config: 引擎配置
    """
    # 如果output_path是"success"，需要先查找文件
    if output_path == "success":
        output_path = await find_image_file(task_id, max_wait_time=10.0)
        if output_path is None:
            output_path = "success"
    
    # 更新executor时间
    await update_task_timing_from_executor(task_id, output_path)
    
    # 检查是否是重试任务
    is_retry_task = "_retry" in task_id
    
    # 打分并检查是否需要转发到更好的模型
    if output_path != "success":
        logger.debug(f"[process_task_after_generation] Starting scoring for task {task_id}")
        score = await score_image_async(task_id, input_config.prompt, output_path)
        
        if score is not None:
            update_task_score(task_id, score)
        
        # 检查是否需要转发到更大的模型
        if (
            score is not None
            and score < 0.7
            and engine.model_class_name in ["sd3", "sd3.5"]
            and not is_retry_task
        ):
            logger.info(
                f"[process_task_after_generation] Task {task_id} score {score} < 0.7, forwarding to better model"
            )
            # Get original_ddl from engine_config or task_logs
            task_original_ddl = getattr(engine_config, 'original_ddl', None)
            if task_original_ddl is None:
                with task_logs_lock:
                    if task_id in task_logs and "deadline" in task_logs[task_id]:
                        task_original_ddl = task_logs[task_id]["deadline"]
            await forward_to_better_model(task_id, input_config, score, target_port=8001, original_ddl=task_original_ddl)
        else:
            finalize_and_write_task_log(task_id)
            if is_retry_task:
                logger.info(
                    f"[process_task_after_generation] Task {task_id} is a retry task, no further forwarding"
                )
            elif score is not None and score >= 0.7:
                logger.info(
                    f"[process_task_after_generation] Task {task_id} score {score} >= 0.7, no need to forward"
                )
    else:
        logger.debug(
            f"[process_task_after_generation] Skipping scoring for task {task_id} (no valid image path)"
        )
        finalize_and_write_task_log(task_id)
    
    # Notify scheduler that task is completed (for cascade strategies)
    if engine.search_mode in ["cascade_small", "cascade_large"]:
        scheduler.task_completed(task_id)


async def find_image_file(
    task_id: str,
    max_wait_time: float = 10.0,
    wait_interval: float = 0.2,
) -> Optional[str]:
    """查找图片文件
    
    Args:
        task_id: 任务ID
        max_wait_time: 最大等待时间（秒）
        wait_interval: 检查间隔（秒）
    
    Returns:
        找到的文件路径，如果未找到返回None
    """
    filename_patterns = [
        f"stable_diffusion_3_result_{task_id}.png",
        f"stable_diffusion_3_result_*{task_id}*.png",
        f"*stable_diffusion_3_result*{task_id}*.png",
    ]
    
    current_dir = os.getcwd()
    api_server_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(api_server_dir))
    
    search_dirs = [
        os.path.join(current_dir, "results"),
        os.path.join(project_root, "scripts", "results"),
        os.path.join(project_root, "results"),
    ]
    
    filtered_dirs = []
    for d in search_dirs:
        abs_d = os.path.abspath(d)
        if os.path.exists(abs_d) or os.path.exists(os.path.dirname(abs_d)):
            filtered_dirs.append(abs_d)
    search_dirs = list(set(filtered_dirs))
    
    total_waited = 0
    while total_waited < max_wait_time:
        for search_dir in search_dirs:
            if not os.path.exists(search_dir):
                continue
            for pattern in filename_patterns:
                search_pattern = os.path.join(search_dir, pattern)
                try:
                    matching_files = glob.glob(search_pattern)
                    for image_path in matching_files:
                        if os.path.exists(image_path):
                            if await verify_image_integrity(image_path, task_id):
                                logger.info(
                                    f"[find_image_file] Task {task_id} - Found image: {image_path}"
                                )
                                # 更新task_logs中的图片路径
                                with task_logs_lock:
                                    if task_id in task_logs:
                                        task_logs[task_id]["image_path"] = image_path
                                    else:
                                        # 检查是否是重试任务
                                        for orig_id, log_data in task_logs.items():
                                            if log_data.get("second_task_id") == task_id:
                                                task_logs[orig_id]["image_path"] = image_path
                                                break
                                return image_path
                except Exception as e:
                    logger.debug(f"[find_image_file] Error searching {search_pattern}: {e}")
        
        await asyncio.sleep(wait_interval)
        total_waited += wait_interval
    
    logger.warning(
        f"[find_image_file] Task {task_id} - Image file not found after {max_wait_time}s"
    )
    return None


async def find_image_and_process_task(
    task_id: str,
    input_config: InputConfig,
    max_wait_time: float = 10.0,
    wait_interval: float = 0.2,
):
    """在后台查找图片文件并处理后续逻辑（打分、转发等）
    
    Args:
        task_id: 任务ID
        input_config: 输入配置
        max_wait_time: 最大等待时间（秒）
        wait_interval: 检查间隔（秒）
    """
    # 构造文件名模式
    filename_patterns = [
        f"stable_diffusion_3_result_{task_id}.png",
        f"stable_diffusion_3_result_*{task_id}*.png",
        f"*stable_diffusion_3_result*{task_id}*.png",
    ]
    
    # 搜索目录
    current_dir = os.getcwd()
    api_server_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(api_server_dir))
    
    search_dirs = [
        os.path.join(current_dir, "results"),
        os.path.join(project_root, "scripts", "results"),
        os.path.join(project_root, "results"),
    ]
    
    filtered_dirs = []
    for d in search_dirs:
        abs_d = os.path.abspath(d)
        if os.path.exists(abs_d) or os.path.exists(os.path.dirname(abs_d)):
            filtered_dirs.append(abs_d)
    search_dirs = list(set(filtered_dirs))
    
    # 等待文件生成
    total_waited = 0
    while total_waited < max_wait_time:
        for search_dir in search_dirs:
            if not os.path.exists(search_dir):
                continue
            for pattern in filename_patterns:
                search_pattern = os.path.join(search_dir, pattern)
                try:
                    matching_files = glob.glob(search_pattern)
                    for image_path in matching_files:
                        if os.path.exists(image_path):
                            if await verify_image_integrity(image_path, task_id):
                                logger.info(
                                    f"[find_image_and_process_task] Task {task_id} - Found image: {image_path}"
                                )
                                # 更新task_logs中的图片路径
                                with task_logs_lock:
                                    if task_id in task_logs:
                                        task_logs[task_id]["image_path"] = image_path
                                    else:
                                        # 检查是否是重试任务
                                        for orig_id, log_data in task_logs.items():
                                            if log_data.get("second_task_id") == task_id:
                                                task_logs[orig_id]["image_path"] = image_path
                                                break
                                
                                # 更新executor时间
                                await update_task_timing_from_executor(task_id, image_path)
                                
                                # 打分并检查是否需要转发
                                is_retry_task = "_retry" in task_id
                                if not is_retry_task:
                                    logger.debug(f"[find_image_and_process_task] Starting scoring for task {task_id}")
                                    score = await score_image_async(task_id, input_config.prompt, image_path)
                                    
                                    if score is not None:
                                        update_task_score(task_id, score)
                                        
                                        # 检查是否需要转发到更大的模型
                                        if (
                                            score < 0.7
                                            and engine.model_class_name in ["sd3", "sd3.5"]
                                        ):
                                            logger.info(
                                                f"[find_image_and_process_task] Task {task_id} score {score} < 0.7, forwarding to better model"
                                            )
                                            await forward_to_better_model(task_id, input_config, score, target_port=8001)
                                        else:
                                            finalize_and_write_task_log(task_id)
                                            if score >= 0.7:
                                                logger.info(
                                                    f"[find_image_and_process_task] Task {task_id} score {score} >= 0.7, no need to forward"
                                                )
                                else:
                                    # 重试任务，直接完成
                                    finalize_and_write_task_log(task_id)
                                    logger.info(
                                        f"[find_image_and_process_task] Task {task_id} is a retry task, no forwarding"
                                    )
                                
                                
                                return image_path
                except Exception as e:
                    logger.debug(f"[find_image_and_process_task] Error searching {search_pattern}: {e}")
        
        await asyncio.sleep(wait_interval)
        total_waited += wait_interval
    
    # 超时未找到文件
    logger.warning(
        f"[find_image_and_process_task] Task {task_id} - Image file not found after {max_wait_time}s"
    )
    # 即使找不到文件，也更新executor时间并完成日志
    await update_task_timing_from_executor(task_id, "success")
    finalize_and_write_task_log(task_id)
    # Notify scheduler that task is completed (for cascade strategies)
    return None


def create_engine(args: argparse.Namespace) -> AsyncServingEngine:
    """Create AsyncServingEngine from arguments."""
    # Convert args to hetuDiTArgs
    engine_args = hetuDiTArgs(
        model=args.model,
        download_dir=args.download_dir,
        trust_remote_code=args.trust_remote_code,
        # Parallel configs
        data_parallel_degree=args.data_parallel_degree,
        use_cfg_parallel=args.use_cfg_parallel,
        ulysses_degree=args.ulysses_degree,
        ring_degree=args.ring_degree,
        tensor_parallel_degree=args.tensor_parallel_degree,
        pipefusion_parallel_degree=args.pipefusion_parallel_degree,
        use_parallel_text_encoder=args.use_parallel_text_encoder,
        text_encoder_tensor_parallel_degree=args.text_encoder_tensor_parallel_degree,
        # Runtime configs
        warmup_steps=args.warmup_steps,
        use_parallel_vae=args.use_parallel_vae,
        use_torch_compile=args.use_torch_compile,
        use_onediff=args.use_onediff,
        adjust_strategy=args.adjust_strategy,
        # machine id
        machine_num=args.machine_nums,
        use_disaggregated_encode_decode=args.use_disaggregated_encode_decode,
        encode_worker_ids=args.encode_worker_ids,
        decode_worker_ids=args.decode_worker_ids,
        stage_level=args.stage_level,
    )

    # Create engine configs
    engine_config, input_config = engine_args.create_config(is_serving=True)
    if args.model_class == "sd3" or args.model_class == "sd3.5":
        serving_config = ServingConfig(
            engine_config, input_config, StableDiffusion3Pipeline
        )
    elif args.model_class == "cogvideox":
        serving_config = ServingConfig(engine_config, input_config, CogVideoXPipeline)
    elif args.model_class == "flux":
        serving_config = ServingConfig(engine_config, input_config, FluxPipeline)
    elif args.model_class == "hunyuandit":
        serving_config = ServingConfig(engine_config, input_config, HunyuanDiTPipeline)
    elif args.model_class == "hunyuanvideo":
        serving_config = ServingConfig(
            engine_config, input_config, HunyuanVideoPipeline
        )
    else:
        raise ValueError(f"Invalid model class: {args.model_class}")

    # Create engine
    return AsyncServingEngine.from_engine_args(
        serving_config,
        args.search_mode,
        args.use_disaggregated_encode_decode,
        args.stage_level,
        args.encode_worker_ids,
        args.decode_worker_ids,
        args.model_class,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", type=str, default=None)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--ssl-keyfile", type=str, default=None)
    parser.add_argument("--ssl-certfile", type=str, default=None)
    parser.add_argument(
        "--ssl-ca-certs", type=str, default=None, help="The CA certificates file"
    )
    parser.add_argument(
        "--ssl-cert-reqs",
        type=int,
        default=int(ssl.CERT_NONE),
        help="Whether client certificate is required (see stdlib ssl module's)",
    )
    parser.add_argument(
        "--root-path",
        type=str,
        default=None,
        help="FastAPI root_path when app is behind a path based routing proxy",
    )
    # ========== for scheduler =========
    parser.add_argument(
        "--scheduler-strategy",
        type=str,
        default="fifo",
        help="Scheduling strategy to use (priority, fifo, ilp_fix, or ilp_random)",
    )
    # ========== for scheduler =========
    # Add hetuDiTArgs for model class
    parser.add_argument("--model-class", type=str, default="sd3")

    # Add hetuDiTArgs for search mode
    parser.add_argument("--search-mode", type=str, default="random")

    # Add hetuDiTArgs for multi machine serving
    parser.add_argument(
        "--machine_nums",
        type=int,
        default=1,
        help="the number of machines in the cluster",
    )
    parser.add_argument(
        "--use_disaggregated_encode_decode",
        action="store_true",
        help="Whether to use disaggregated encode decode, and default only use machine_id=0 to do encode and decode",
    )
    parser.add_argument(
        "--encode_worker_ids",
        type=int,
        nargs="*",
        default=None,
        help="machines to do text encode.",
    )
    parser.add_argument(
        "--decode_worker_ids",
        type=int,
        nargs="*",
        default=None,
        help="machines to do vae decode.",
    )
    parser.add_argument(
        "--stage_level", action="store_true", help="Whether to use vae downscale"
    )
    parser.add_argument(
        "--profile-on-startup",
        action="store_true",
        help="Run the profiler before serving requests",
    )
    parser.add_argument(
        "--profile-repeat",
        type=int,
        default=1,
        help="How many times to repeat each profiled configuration",
    )
    parser.add_argument(
        "--large-model-class",
        type=str,
        default=None,
        help="Model class for large model profiling (e.g., 'flux', 'sd3.5'). "
             "Used by cascade_small scheduler to estimate large model execution time.",
    )
    # Add hetuDiTArgs specific arguments
    parser = hetuDiTArgs.add_cli_args(parser)
    args = parser.parse_args()

    # Create engine
    global engine, PROFILE_ON_STARTUP, PROFILE_REPEAT_TIMES
    engine = create_engine(args)
    engine.post_init()

    PROFILE_ON_STARTUP = args.profile_on_startup
    PROFILE_REPEAT_TIMES = max(1, args.profile_repeat)

    if torch.cuda.is_available():
        device_name = torch.cuda.get_device_name(0)
    else:
        device_name = "cpu"

    engine.model_profiler = ModelProfiler(
        model_name=engine.model_class_name,
        device=device_name,
    )
    
    # Create large model profiler for cascade_small strategy
    large_model_profiler = None
    if args.large_model_class and args.scheduler_strategy == "cascade_small":
        large_model_profiler = ModelProfiler(
            model_name=args.large_model_class,
            device=device_name,
        )
        logger.info(f"[API Server] Created large model profiler for '{args.large_model_class}'")

    # ========== init scheduler =========
    global scheduler
    scheduler = Scheduler(
        strategy=args.scheduler_strategy,
        search_mode=args.search_mode,
        model_profiler=engine.model_profiler,
        large_model_profiler=large_model_profiler,
    )
    logger.info(f"[API Server] use schedule strategy '{args.scheduler_strategy}')")

    # Start server
    app.root_path = args.root_path
    # 使用命令行传入的host参数，如果没有指定则使用get_loopback_host()
    server_host = args.host if args.host is not None else get_loopback_host()
    uvicorn.run(
        app,
        host=server_host,
        port=args.port,
        log_level="debug",
        timeout_keep_alive=TIMEOUT_KEEP_ALIVE,
        ssl_keyfile=args.ssl_keyfile,
        ssl_certfile=args.ssl_certfile,
        ssl_ca_certs=args.ssl_ca_certs,
        ssl_cert_reqs=args.ssl_cert_reqs,
    )


def determine_parallel_degrees_with_worker_ids(
    height: int,
    width: int,
    num_frames: int,
    max_degrees: int = 8,
    request_num=0,
    use_text_encoder_parallel=False,
):
    """
    Determine parallelism parameters based on input image resolution.
    Only apply the first rule whose resulting degree product does not exceed max_degrees.

    Return values:
    (data_parallel_degree, use_cfg_parallel, ulysses_degree, ring_degree,
     tensor_parallel_degree, pipefusion_parallel_degree)
    """
    img_size = height * width * num_frames

    # Defaults
    data_parallel_degree = 1
    use_cfg_parallel = False
    ulysses_degree = 1
    ring_degree = 1
    tensor_parallel_degree = 1
    pipefusion_parallel_degree = 1

    # Random ruled candidates in order: (condition, new degrees tuple)
    if num_frames <= 1:
        rules = [
            (img_size <= 256 * 128, (2, 1, 1, 1)),  # default
            (img_size <= 256 * 256, (2, 1, 1, 1)),  # ulysses=2 2111
            (img_size <= 256 * 512, (1, 2, 1, 1)),  # ulysses=2, pipefusion=2 2112
            (img_size <= 512 * 512, (1, 1, 2, 1)),  # ulysses=2, ring=2 2211
            (img_size <= 1024 * 512, (1, 2, 1, 1)),  # tensor=2, pipefusion=2 1122
            (True, (2, 1, 1, 1)),  # ulysses=2, ring=2, pipefusion=2 2212
        ]
    else:
        rules = [
            (img_size <= 192 * 912 * 9, (2, 1, 1, 1)),  # default
            (img_size <= 192 * 384 * 9, (2, 1, 1, 1)),  # ulysses=2 2111
            (img_size <= 384 * 384 * 9, (1, 2, 1, 1)),  # ulysses=4, 4111
            (img_size <= 768 * 384 * 9, (1, 2, 1, 1)),  # ulysses=2, ring=2 2211
            (img_size <= 768 * 768 * 9, (1, 1, 2, 1)),  # tensor=4, 1141
            (True, (1, 1, 2, 1)),  # ulysses=2, ring=4, pipefusion=2 2411
        ]

    for condition, (uly, ring, tensor, pipe) in rules:
        if condition:
            total_degree = data_parallel_degree * uly * ring * tensor * pipe
            if total_degree <= max_degrees:
                ulysses_degree = uly
                ring_degree = ring
                tensor_parallel_degree = tensor
                pipefusion_parallel_degree = pipe
            break  # Only apply the first matching rule
    needed_workers = (
        data_parallel_degree
        * ulysses_degree
        * ring_degree
        * tensor_parallel_degree
        * pipefusion_parallel_degree
    )
    worker_ids = sorted(random.sample(range(max_degrees - 1), needed_workers))
    logger.debug(
        f" in determine_parallel_degrees_with_worker_ids worker_ids = {worker_ids}"
    )
    if use_text_encoder_parallel:

        def random_power_of_two_fast(num):
            max_exp = int(math.log2(num))
            exp = random.randint(0, max_exp)
            return 2**exp

        parallel_world_size = (
            data_parallel_degree
            * ulysses_degree
            * ring_degree
            * tensor_parallel_degree
            * pipefusion_parallel_degree
        )
        text_encoder_tensor_parallel_degree = random_power_of_two_fast(
            parallel_world_size
        )
        return (
            data_parallel_degree,
            use_cfg_parallel,
            ulysses_degree,
            ring_degree,
            tensor_parallel_degree,
            pipefusion_parallel_degree,
            text_encoder_tensor_parallel_degree,
            worker_ids,
        )
    else:
        return (
            data_parallel_degree,
            use_cfg_parallel,
            ulysses_degree,
            ring_degree,
            tensor_parallel_degree,
            pipefusion_parallel_degree,
            1,
            worker_ids,
        )


def determine_parallel_degrees(
    height: int,
    width: int,
    num_frames: int,
    max_degrees: int = 8,
    use_text_encoder_parallel: bool = False,
    use_cascade_parallelism: bool = False,
):
    """
    Determine parallelism parameters based on input image resolution.
    Only apply the first rule whose resulting degree product does not exceed max_degrees.
    
    If use_cascade_parallelism is True, use parallelism from cascade data instead of rules.

    Return values:
    (data_parallel_degree, use_cfg_parallel, ulysses_degree, ring_degree,
     tensor_parallel_degree, pipefusion_parallel_degree)
    """
    img_size = height * width * num_frames

    # Defaults
    data_parallel_degree = 1
    use_cfg_parallel = False
    ulysses_degree = 1
    ring_degree = 1
    tensor_parallel_degree = 1
    pipefusion_parallel_degree = 1
    
    # If using cascade parallelism data (for FIFO comparison), get k from cascade data
    if use_cascade_parallelism:
        # Note: This function receives (height, width, ...) as parameters
        # get_next_cascade_parallelism expects (width, height)
        # Log for debugging
        logger.info(f"[FIFO-Cascade] Looking for parallelism: received height={height}, width={width}, searching for {width}x{height}")
        cascade_k = get_next_cascade_parallelism(width, height)
        if cascade_k is not None and cascade_k > 0:
            # Use cascade_k as ulysses_degree
            if cascade_k <= max_degrees:
                ulysses_degree = cascade_k
                logger.info(f"[FIFO-Cascade] Using cascade parallelism: k={cascade_k} for {width}x{height}")
            else:
                logger.warning(f"[FIFO-Cascade] Cascade k={cascade_k} exceeds max_degrees={max_degrees}, using default")
        else:
            logger.warning(f"[FIFO-Cascade] No cascade data for {width}x{height}, using default parallelism")
    else:
        # Original rule-based parallelism determination
        # Random Ruled candidates in order: (condition, new degrees tuple)
        if engine.model_class == HunyuanDiTPipeline:
            rules = [
                (img_size <= 768 * 768, (1, 1, 1, 1)),  # default
                (img_size <= 1024 * 1024, (2, 1, 1, 1)),  # ulysses=2, ring=2 2211
                (img_size <= 2048 * 2048, (4, 1, 1, 1)),  # tensor=2, pipefusion=2 1122
                (True, (8, 1, 1, 1)),  # ulysses=2, ring=2, pipefusion=2 2212
            ]
        elif engine.model_class == StableDiffusion3Pipeline:
            rules = [
                (img_size <= 1024 * 1536, (1, 1, 1, 1)),
                (True, (2, 1, 1, 1)),
            ]
        elif engine.model_class == FluxPipeline:
            rules = [
                (img_size <= 512 * 512, (1, 1, 1, 1)),  # default
                (img_size <= 1536 * 1536, (2, 1, 1, 1)),  # ulysses=2 2111
                (True, (4, 1, 1, 1)),  # ulysses=2, ring=2, pipefusion=2 2212
            ]
        elif engine.model_class == CogVideoXPipeline:
            rules = [
                (img_size <= 768 * 1024 * 33, (1, 1, 1, 1)),
                (img_size <= 1024 * 1024 * 65, (2, 1, 1, 1)),
                (True, (4, 1, 1, 1)),
            ]

        elif engine.model_class == HunyuanVideoPipeline:
            rules = [
                (img_size <= 720 * 1280 * 17, (1, 1, 1, 1)),
                (img_size <= 720 * 1280 * 33, (2, 1, 1, 1)),  # default
                (img_size <= 720 * 1280 * 65, (4, 1, 1, 1)),  # ulysses=2 2111
                (True, (8, 1, 1, 1)),  # ulysses=2, ring=2, pipefusion=2 2212
            ]
        elif num_frames <= 1:
            rules = [
                (img_size <= 256 * 128, (1, 1, 1, 1)),  # default
                (img_size <= 256 * 256, (2, 1, 1, 1)),  # ulysses=2 2111
                (img_size <= 256 * 512, (1, 4, 1, 1)),  # ulysses=2, pipefusion=2 2112
                (img_size <= 512 * 512, (2, 2, 1, 1)),  # ulysses=2, ring=2 2211
                (img_size <= 1024 * 512, (1, 1, 2, 2)),  # tensor=2, pipefusion=2 1122
                (True, (2, 2, 1, 2)),  # ulysses=2, ring=2, pipefusion=2 2212
            ]
        else:
            rules = [
                (img_size <= 192 * 912 * 9, (1, 1, 1, 1)),  # default
                (img_size <= 192 * 384 * 9, (2, 1, 1, 1)),  # ulysses=2 2111
                (img_size <= 384 * 384 * 9, (4, 1, 1, 1)),  # ulysses=2, pipefusion=2 2112
                (img_size <= 768 * 384 * 9, (2, 2, 1, 1)),  # ulysses=2, ring=2 2211
                (img_size <= 768 * 768 * 9, (1, 1, 4, 1)),  # tensor=2, pipefusion=2 1122
                (True, (2, 4, 1, 1)),  # ulysses=2, ring=2, pipefusion=2 2212
            ]

        for condition, (uly, ring, tensor, pipe) in rules:
            if condition:
                total_degree = data_parallel_degree * uly * ring * tensor * pipe
                if total_degree <= max_degrees:
                    ulysses_degree = uly
                    ring_degree = ring
                    tensor_parallel_degree = tensor
                    pipefusion_parallel_degree = pipe
                break  # Only apply the first matching rule

    if use_text_encoder_parallel:

        def random_power_of_two_fast(num):
            max_exp = int(math.log2(num))
            exp = random.randint(0, max_exp)
            return 2**exp

        parallel_world_size = (
            data_parallel_degree
            * ulysses_degree
            * ring_degree
            * tensor_parallel_degree
            * pipefusion_parallel_degree
        )
        text_encoder_tensor_parallel_degree = random_power_of_two_fast(
            parallel_world_size
        )
        return (
            data_parallel_degree,
            use_cfg_parallel,
            ulysses_degree,
            ring_degree,
            tensor_parallel_degree,
            pipefusion_parallel_degree,
            text_encoder_tensor_parallel_degree,
        )
    else:
        return (
            data_parallel_degree,
            use_cfg_parallel,
            ulysses_degree,
            ring_degree,
            tensor_parallel_degree,
            pipefusion_parallel_degree,
            1,
        )


async def profile_task(repeat_times=1):
    if not engine.model_profiler.load_cache():
        task_configs, max_bs = engine.model_profiler.generate_task_config()
        for i, (parallel_config, height, width, num_frames) in enumerate(
            tqdm(task_configs, desc="Profiling tasks")
        ):
            # Only batch size 1 for parallel configs other than (1,1,1,1)
            if parallel_config != (1, 1, 1, 1):
                batchsizes = [1]
            else:
                batchsizes = [i for i in range(1, max_bs + 1) if i & (i - 1) == 0]
            for j in batchsizes:
                engine_config, input_config = create_new_config(
                    old_engine_config=engine.engine_config,
                    ulysses_degree=parallel_config[0],
                    ring_degree=parallel_config[1],
                    tensor_parallel_degree=parallel_config[2],
                    pipefusion_parallel_degree=parallel_config[3],
                    prompt="Model_Profiler" if j == 1 else ["Model_Profiler"] * j,
                    negative_prompt="nagative prompt"
                    if j == 1
                    else ["nagative prompt"] * j,
                    height=height,
                    width=width,
                    num_frames=num_frames,
                    num_inference_steps=engine.model_profiler.steps,
                )
                task_id = f"parallel_{parallel_config}_height_{height}_width_{width}_frame_{num_frames}_batchsize_{j}"

                for _ in range(
                    4 * repeat_times if i == len(task_configs) - 1 else repeat_times
                ):
                    await engine.run_task(
                        input_config=input_config,
                        engine_config=engine_config,
                        task_id=task_id,
                    )

        engine.model_profiler.save_cache()
    logger.info("Profiling completed...")


if __name__ == "__main__":
    main()
