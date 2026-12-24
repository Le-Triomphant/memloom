"""Real ONNX CPU integration test using the downloaded BAAI/bge-small-zh-v1.5 int8 model."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

from agent_memory.config import load_config
from agent_memory.service import MemoryService

_MODEL_DIR_ENV = (
    os.environ.get("MEMLOOM_TEST_MODEL_DIR", "").strip()
    or os.environ.get("AGENT_MEMORY_TEST_MODEL_DIR", "").strip()
)
MODEL_DIR = Path(_MODEL_DIR_ENV) if _MODEL_DIR_ENV else None


def _gpu_used_mib() -> int | None:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return int(proc.stdout.strip().splitlines()[0].strip())
    except Exception:
        pass
    return None


def _gpu_active_pids() -> set[int] | None:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode != 0:
            return None
        pids: set[int] = set()
        for line in proc.stdout.splitlines():
            m = re.search(r"\b(\d+)\b", line)
            if m:
                pids.add(int(m.group(1)))
        return pids
    except Exception:
        return None


@pytest.mark.skipif(
    MODEL_DIR is None or not MODEL_DIR.is_dir(),
    reason="Set MEMLOOM_TEST_MODEL_DIR (or AGENT_MEMORY_TEST_MODEL_DIR) to a local bge-small-zh-v1.5 ONNX model directory",
)
def test_real_cpu_offline_fallback_synonym_search_and_zero_gpu(tmp_path: Path, monkeypatch) -> None:
    assert MODEL_DIR is not None
    monkeypatch.setenv("MEMORY_API_KEY", "")
    gpu_before = _gpu_used_mib()
    (tmp_path / "config.toml").write_text(
        f"""
[paths]
models_dir = "{MODEL_DIR.parent.as_posix()}"

[embedder.offline_fallback]
enabled = true
provider = "CPUExecutionProvider"
model_id = "BAAI/bge-small-zh-v1.5"
model_dir = "bge-small-zh-v1.5"
dtype_or_quant = "onnx_int8"
target_dim = 512
supports_mrl = false

[vault_git]
auto_commit = false
""",
        encoding="utf-8",
    )
    cfg = load_config(tmp_path, load_dotenv_file=False)
    svc = MemoryService(cfg)

    w1 = svc.write_memory(
        "cv2.imwrite 写入含中文路径的图片时静默返回 False，必须改用 cv2.imencode 再二进制写盘。",
        title="OpenCV中文路径写图坑",
        source_agent="agent-a",
    )
    svc.write_memory(
        "数据库备份任务默认每周日凌晨执行，并保留最近四份完整快照。",
        title="数据库备份策略",
        source_agent="agent-b",
    )
    # Without cloud key, primary is queued while local CPU fallback is already 100% indexed!
    assert w1["embed_status"] == "queued"
    st = svc.status()
    assert st.vector_coverage_by_role["offline_fallback"] == 1.0
    assert st.pending_embed_by_role["primary"] == 2

    # Synonym query with ZERO overlapping Chinese words hits via real ONNX CPU fallback!
    res = svc.search_memory("照片存汉字目录失败怎么修", top_k=3)
    assert res.mode_used == "hybrid_offline_fallback"
    assert res.hits[0].item_id == w1["id"]

    # Confirm ONNX session runs strictly on CPUExecutionProvider and this process never allocates GPU VRAM.
    session = getattr(svc.router.fallback, "_session", None)
    assert session is not None
    assert session.get_providers() == ["CPUExecutionProvider"]

    gpu_pids = _gpu_active_pids()
    if gpu_pids is not None:
        assert os.getpid() not in gpu_pids

    gpu_after = _gpu_used_mib()
    if gpu_before is not None and gpu_after is not None:
        assert gpu_after - gpu_before <= 8

    # Also verify tight token_budget cap (GPT review medium finding)
    res_tight = svc.search_memory("照片存汉字目录失败", top_k=2, token_budget=50)
    assert res_tight.token_used_est <= 50
