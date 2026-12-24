"""Stage 1 tests: Vault SoT, Chinese+English FTS5 dual index, crash recovery, rebuild, and Memory.md import."""

from __future__ import annotations

from pathlib import Path

from agent_memory.config import load_config
from agent_memory.importer import import_markdown_memory
from agent_memory.schema import ReviewQueueEntry
from agent_memory.service import MemoryService
from agent_memory.vault_io import append_review_entry

MIXED_SAMPLES = [
    ("cv2中文路径写图坑", "cv2.imwrite 对含中文路径静默返回 False，必须改用 cv2.imencode 再二进制落盘。", ["opencv", "windows"]),
    ("zipfile超长路径", "Python zipfile.extractall 遇到超 MAX_PATH 260 字符抛 FileNotFoundError，句柄未关删文件报 WinError 32。", ["python", "zip"]),
    ("OpenList MCP 406", "OpenList v4.2.10 内置 MCP 缺少 Accept: application/json, text/event-stream 会返回 HTTP 406。", ["openlist", "mcp"]),
    ("沙箱低完整性标签", "Sandboxed shell writes under D:\\Workspace\\demo may inherit Mandatory Label Low, causing child exe EPERM; fix with icacls /setintegritylevel M.", ["sandbox", "acl"]),
    ("LibreOffice单实例卡死", "soffice.bin 挂起孤儿进程会卡死 convert-to pdf，必须 taskkill /F /T /IM soffice.bin 清理进程树。", ["libreoffice"]),
    ("流量配额策略", "代理每月流量上限 100GB，大数据集与冷归档优先走直连对象存储或镜像源。", ["network", "archive"]),
    ("PS5.1中文编码", "PowerShell 5.1 脚本含中文必须保存 UTF-8 带 BOM 并设 Console OutputEncoding 为 UTF8。", ["powershell"]),
    ("pip缓存占C盘", "pip 装 torch 等大包会缓存到 %LOCALAPPDATA%\\pip\\cache，需加 --no-cache-dir 或迁移 uv 缓存到 D:\\cache\\uv-cache。", ["pip", "disk"]),
    ("pdftotext乱码", "Git Bash 下 pdftotext 是 xpdf 4.06 默认 Latin-1，必须加 -layout -enc UTF-8。", ["pdf"]),
    ("tar中文目录失败", "Windows bsdtar 解压到含中文路径报 Invalid argument，中文路径下 zip 一律用 Python zipfile。", ["tar"]),
    ("Git Bash无pkill", "本机 Git Bash 2.55 没有 pkill 和 killall，停进程统一用 taskkill /F /T /PID。", ["gitbash"]),
    ("TEMP目录inspect冲突", "%TEMP% 根目录存在历史遗留 inspect.py 会顶掉标准库 inspect，临时脚本放子目录跑。", ["python"]),
    ("WeFlow配置无BOM", "WeFlow-config.json 必须无 BOM，带 BOM 启动即崩；AstrBot cmd_config.json 相反必须带 BOM。", ["bom"]),
    ("curl.exe跨版本", "PowerShell 7.6 已移除 curl/wget 别名，跨 5.1 与 7 一律显式写 curl.exe。", ["powershell"]),
    ("conda内核派发", "conda 子环境直接跑 python -m nbconvert，避免 python -m jupyter 派发回 base。", ["conda"]),
    ("Agent-A MCP路径", "Agent-A 全局 MCP 配置在 C:/Users/demo-user/.config/agent-a/mcp_config.json。", ["mcp", "agent-a"]),
    ("Agent-B配置路径", "Agent-B CLI 与桌面端共享配置位于 D:/Workspace/agent-b/config.toml。", ["mcp", "agent-b"]),
    ("冷归档恢复", "恢复 2026-12-21 冷归档 tar 包用 Python tarfile.open(p).extractall('D:/Workspace')。", ["archive"]),
    ("主Embedding模型", "主嵌入采用 OpenAI 兼容 text-embedding-demo 原生 1536 维，支持长上下文与 MRL。", ["embedding"]),
    ("睡眠整合独立网关", "睡眠整合器独立调用 https://llm.example.com/v1，与主嵌入 API Key 完全解耦。", ["consolidator"]),
]


def _make_cfg(tmp_path: Path):
    (tmp_path / "config.toml").write_text(
        '[embedder.offline_fallback]\nenabled = false\n[vault_git]\nauto_commit = true\n',
        encoding="utf-8",
    )
    return load_config(tmp_path, load_dotenv_file=False)


def test_mixed_chinese_english_fts_and_rebuild(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    svc = MemoryService(cfg)

    written_ids: list[str] = []
    for title, body, tags in MIXED_SAMPLES:
        res = svc.write_memory(
            body,
            layer="episodic",
            title=title,
            tags=tags,
            source_agent="antigravity",
            allow_embed_inline=False,
        )
        assert res["indexed_fts"] is True
        written_ids.append(res["id"])

    # Also persist a durable review queue entry in vault/ to verify rebuild preserves it.
    rev = ReviewQueueEntry(
        action_type="update_procedural",
        proposed={"slug": "test-rule", "title": "Test", "content": "Rule body"},
        evidence_ids=[written_ids[0]],
        reason="Preserve across rebuild",
    )
    append_review_entry(cfg, rev)

    # Search exact error code, Windows path, and Chinese long phrase with FTS-only (no vectors).
    r_err = svc.search_memory("WinError 32", mode="fts")
    assert r_err.mode_used == "fts_fallback"
    assert any("zipfile" in h.title for h in r_err.hits)

    r_http = svc.search_memory("HTTP 406", mode="fts")
    assert any("OpenList" in h.title for h in r_http.hits)

    r_path = svc.search_memory(r"D:\cache\uv-cache", mode="fts")
    assert any("pip" in h.title for h in r_path.hits)

    r_zh = svc.search_memory("含中文路径静默返回", mode="fts")
    assert any("cv2" in h.title for h in r_zh.hits)

    # Simulate crash-truncated trailing JSONL line in inbox; rebuild must tolerate it without crashing.
    inbox_files = list(cfg.paths.inbox_dir.glob("*.jsonl"))
    assert len(inbox_files) == 1
    with inbox_files[0].open("ab") as fh:
        fh.write(b'{"id":"evt_broken","content":"truncated')

    # 1. In-place rebuild
    rep1 = svc.rebuild()
    assert rep1.items_indexed == len(MIXED_SAMPLES)
    assert rep1.reviews_projected == 1
    assert any("malformed JSONL" in w for w in rep1.warnings)

    # 2. Cold rebuild after deleting cache/memory.db completely
    cfg.paths.db_path.unlink()
    for wal in cfg.paths.cache_dir.glob("memory.db-*"):
        wal.unlink()
    rep2 = svc.rebuild()
    assert rep2.items_indexed == len(MIXED_SAMPLES)
    assert rep2.reviews_projected == 1

    # Verify search and review_queue match after full DB deletion & rebuild
    r_after = svc.search_memory("soffice.bin 孤儿进程", mode="fts")
    assert any("LibreOffice" in h.title for h in r_after.hits)
    rev_list = svc.review(status="pending")
    assert rev_list["count"] == 1
    assert rev_list["entries"][0]["id"] == rev.id


def test_memory_md_idempotent_import(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    sample_md = tmp_path / "Memory.md"
    original = (
        "# Workspace 临时记忆\n\n"
        "## 1. 网络与云存储约束\n\n"
        "- 代理每月 100GB，冷归档走对象存储直连。\n\n"
        "## 2. 本地对象网关（OpenList）\n\n"
        "- 部署在 D:\\services\\openlist\\，凭据路径在 data/token-path.txt。\n"
    )
    sample_md.write_text(original, encoding="utf-8")

    rep1 = import_markdown_memory(cfg, sample_md)
    assert rep1.sections_found == 2
    assert rep1.imported == 2
    assert rep1.skipped_duplicate == 0
    assert rep1.blocked_secret == 0

    # Second run must skip all duplicates cleanly; source file untouched.
    rep2 = import_markdown_memory(cfg, sample_md)
    assert rep2.imported == 0
    assert rep2.skipped_duplicate == 2
    assert sample_md.read_text(encoding="utf-8") == original

    svc = MemoryService(cfg)
    hit = svc.search_memory("对象存储直连", mode="fts")
    assert len(hit.hits) >= 1
