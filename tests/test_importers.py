"""Unit tests for optional contrib/importers scripts using synthetic fixtures only."""

from __future__ import annotations

import importlib.util
import json
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
IMPORTERS_DIR = REPO_ROOT / "contrib" / "importers"


def _load_module(name: str, filename: str):
    path = IMPORTERS_DIR / filename
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


EXTRACT = _load_module("memloom_test_extract_multi", "extract_multi_sessions.py")
DISTILL = _load_module("memloom_test_distill_packed", "distill_packed.py")
DEDUP = _load_module("memloom_test_dedup_joint", "dedup_joint_memories.py")

SYNTH_SECRET = "sk-" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6"


def _create_synthetic_sqlite_db(db_path: Path) -> None:
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE session (
            id TEXT PRIMARY KEY,
            parent_id TEXT,
            directory TEXT,
            title TEXT,
            time_created INTEGER,
            time_updated INTEGER,
            time_archived INTEGER,
            time_deleted INTEGER
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE message (
            id TEXT PRIMARY KEY,
            session_id TEXT,
            data TEXT,
            time_created INTEGER,
            sequence INTEGER
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE part (
            id TEXT PRIMARY KEY,
            session_id TEXT,
            message_id TEXT,
            data TEXT,
            time_created INTEGER,
            sequence INTEGER
        )
        """
    )
    sessions = [
        ("s_keep", None, "/workspace/alpha-service", "SQLite WAL tuning", 1735000000000, 1735000060000, None, None),
        ("s_excl", None, "/workspace/tmp/scratch-box", "Disposable scratch", 1735000000000, 1735000060000, None, None),
        ("s_sub", "s_keep", "/workspace/alpha-service", "Subagent task", 1735000000000, 1735000060000, None, None),
    ]
    conn.executemany("INSERT INTO session VALUES (?, ?, ?, ?, ?, ?, ?, ?)", sessions)
    conn.execute(
        "INSERT INTO message VALUES (?, ?, ?, ?, ?)",
        ("m1", "s_keep", json.dumps({"role": "user"}), 1735000001000, 1),
    )
    conn.execute(
        "INSERT INTO message VALUES (?, ?, ?, ?, ?)",
        ("m2", "s_keep", json.dumps({"role": "assistant"}), 1735000002000, 2),
    )
    conn.execute(
        "INSERT INTO part VALUES (?, ?, ?, ?, ?, ?)",
        ("p1", "s_keep", "m1", json.dumps({"type": "text", "text": f"Configure WAL busy_timeout with token {SYNTH_SECRET}"}), 1735000001000, 1),
    )
    conn.execute(
        "INSERT INTO part VALUES (?, ?, ?, ?, ?, ?)",
        ("p2", "s_keep", "m2", json.dumps({"type": "text", "text": "Set PRAGMA busy_timeout = 5000 and avoid sharing keys."}), 1735000002000, 2),
    )
    conn.execute(
        "INSERT INTO message VALUES (?, ?, ?, ?, ?)",
        ("m3", "s_excl", json.dumps({"role": "user"}), 1735000001000, 1),
    )
    conn.execute(
        "INSERT INTO part VALUES (?, ?, ?, ?, ?, ?)",
        ("p3", "s_excl", "m3", json.dumps({"type": "text", "text": "Temporary experiment should be excluded"}), 1735000001000, 1),
    )
    conn.commit()
    conn.close()


def _create_synthetic_jsonl_dir(proj_dir: Path) -> None:
    sub = proj_dir / "proj-beta"
    sub.mkdir(parents=True)
    session_file = sub / "sess_beta_1.jsonl"
    rows = [
        {"type": "user", "cwd": "/workspace/beta", "timestamp": "2026-12-01T10:00:00Z", "message": {"content": [{"type": "text", "text": f"Debug HTTP 406 header issue with key {SYNTH_SECRET}"}]}},
        {"type": "assistant", "timestamp": "2026-12-01T10:00:05Z", "message": {"content": [{"type": "text", "text": "Add Accept: application/json, text/event-stream."}]}},
    ]
    session_file.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")


def test_extract_cli_parameterization_exclude_and_redact(tmp_path: Path, capsys) -> None:
    db_path = tmp_path / "sessions.sqlite"
    jsonl_dir = tmp_path / "projects"
    out_dir = tmp_path / "out_importers"
    missing_zstd = tmp_path / "no_such_zstd_dir"
    _create_synthetic_sqlite_db(db_path)
    _create_synthetic_jsonl_dir(jsonl_dir)

    rc = EXTRACT.main(
        [
            "--sources", "sqlite,jsonl,zstd",
            "--sqlite-db", str(db_path),
            "--jsonl-dir", str(jsonl_dir),
            "--zstd-dir", str(missing_zstd),
            "--exclude-dir-regex", r"(?i)(^|[\\/])tmp([\\/]|$)",
            "--exclude-dir-regex", r"(?i)scratch-box",
            "--out-dir", str(out_dir),
        ]
    )
    assert rc == 0
    captured = capsys.readouterr().out
    assert "[skip]" in captured

    sqlite_ext = out_dir / "sqlite" / "extracted.jsonl"
    sqlite_rows = [json.loads(line) for line in sqlite_ext.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(sqlite_rows) == 1
    assert sqlite_rows[0]["meta"]["session_id"].startswith("sess_")
    assert "s_keep" not in json.dumps(sqlite_rows[0]["meta"])
    assert sqlite_rows[0]["meta"]["directory"].startswith("dir_")
    assert "/workspace/alpha-service" not in json.dumps(sqlite_rows[0]["meta"])
    assert sqlite_rows[0]["meta"]["source_file"].startswith("file_")
    assert sqlite_rows[0]["meta"]["source_file"].endswith(".sqlite")
    assert "sessions.sqlite" not in json.dumps(sqlite_rows[0]["meta"])
    assert SYNTH_SECRET not in sqlite_rows[0]["text"]
    assert "[REDACTED:" in sqlite_rows[0]["text"]

    sqlite_idx_text = (out_dir / "sqlite" / "sessions_index.json").read_text(encoding="utf-8")
    sqlite_idx = json.loads(sqlite_idx_text)
    assert sqlite_idx["stats"]["skipped_excluded_dir"] == 1
    assert sqlite_idx["stats"]["skipped_subagent"] == 1
    assert "s_keep" not in sqlite_idx_text
    assert "/workspace/alpha-service" not in sqlite_idx_text
    assert str(db_path) not in sqlite_idx_text
    assert sqlite_idx["sessions"][0]["session_id"] == sqlite_rows[0]["meta"]["session_id"]

    jsonl_ext = out_dir / "jsonl" / "extracted.jsonl"
    jsonl_rows = [json.loads(line) for line in jsonl_ext.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(jsonl_rows) == 1
    assert jsonl_rows[0]["meta"]["session_id"].startswith("sess_")
    assert "sess_beta_1" not in json.dumps(jsonl_rows[0]["meta"])
    assert "/workspace/beta" not in json.dumps(jsonl_rows[0]["meta"])
    assert SYNTH_SECRET not in jsonl_rows[0]["text"]
    assert "[REDACTED:" in jsonl_rows[0]["text"]


def test_exclude_dir_regex_windows_and_relative_components() -> None:
    patterns = EXTRACT.compile_exclude_patterns([r"(?i)(^|[\\/])tmp([\\/]|$)", r"(?i)(^|[\\/])scratch([\\/]|$)"])
    assert EXTRACT.is_excluded_directory(r"D:\workspace\tmp\demo", patterns) is True
    assert EXTRACT.is_excluded_directory("relative/scratch/job1", patterns) is True
    assert EXTRACT.is_excluded_directory(r"D:\workspace\attempt\demo", patterns) is False


def test_extract_missing_zstandard_reports_install_hint(tmp_path: Path, monkeypatch, capsys) -> None:
    zstd_dir = tmp_path / "zstd_sessions"
    zstd_dir.mkdir()
    real_import = __import__

    def _fake_import(name, *args, **kwargs):
        if name == "zstandard":
            raise ImportError("mock missing zstandard")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", _fake_import)
    rc = EXTRACT.main(["--sources", "zstd", "--zstd-dir", str(zstd_dir), "--out-dir", str(tmp_path / "out")])
    assert rc == 2
    assert 'memloom[importers]' in capsys.readouterr().err


def test_validate_api_config_generic_urls() -> None:
    assert DISTILL.validate_api_config("https://api.openai.com/v1", "test-key") == (True, "")
    assert DISTILL.validate_api_config("http://127.0.0.1:8000/v1", "local-key")[0] is True
    assert DEDUP.validate_api_config("https://llm.example.org/v1", "test-key") == (True, "")

    for bad_url, bad_key in [
        ("", "test-key"),
        ("ftp://example.com/v1", "test-key"),
        ("not-a-url", "test-key"),
        ("https://api.openai.com/v1", ""),
        ("https://user:pass@api.example.com/v1", "test-key"),
        ("https://api.example.com/v1?api_key=leak", "test-key"),
        ("https://api.example.com/v1#secret-fragment", "test-key"),
    ]:
        ok_d, _ = DISTILL.validate_api_config(bad_url, bad_key)
        ok_j, _ = DEDUP.validate_api_config(bad_url, bad_key)
        assert not ok_d
        assert not ok_j


def test_distill_packed_dry_run_rejects_and_sanitizes_bad_url(tmp_path: Path, capsys) -> None:
    in_dir = tmp_path / "importers"
    (in_dir / "sqlite").mkdir(parents=True)
    (in_dir / "sqlite" / "extracted.jsonl").write_text("", encoding="utf-8")
    rc = DISTILL.main(
        [
            "--in-dir", str(in_dir),
            "--sources", "sqlite",
            "--api-base", "https://alice:hunter2@api.example.com/v1?token=leak#frag",
            "--dry-run",
        ]
    )
    assert rc == 2
    captured = capsys.readouterr()
    combined = captured.out + captured.err
    assert "hunter2" not in combined
    assert "token=leak" not in combined
    assert "#frag" not in combined


def test_distill_packed_dry_run_and_redaction(tmp_path: Path, capsys) -> None:
    in_dir = tmp_path / "importers"
    src_dir = in_dir / "sqlite"
    src_dir.mkdir(parents=True)
    ext_file = src_dir / "extracted.jsonl"
    samples = [
        {"meta": {"source": "sqlite", "session_id": "a1", "title": "SQLite WAL", "directory": "/ws/db"}, "text": "SQLite WAL busy_timeout tuning"},
        {"meta": {"source": "sqlite", "session_id": "a2", "title": "SQLite lock", "directory": "/ws/db"}, "text": "SQLite WAL lock retry strategy"},
        {"meta": {"source": "sqlite", "session_id": "b1", "title": "Docker build", "directory": "/ws/ops"}, "text": "Docker multi-stage cache optimization"},
    ]
    ext_file.write_text("\n".join(json.dumps(s) for s in samples), encoding="utf-8")

    rc = DISTILL.main(
        [
            "--in-dir", str(in_dir),
            "--sources", "sqlite",
            "--stop-dir", "/ws/generic",
            "--api-base", "https://api.example.com/v1",
            "--model", "demo-chat",
            "--dry-run",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "[pack] sessions=3" in out
    assert "api_base=https://api.example.com/v1" in out

    # Verify outbound + response redaction in distill_batch
    captured_messages = []

    class _FakeCompletions:
        def create(self, **kwargs):
            captured_messages.append(kwargs["messages"])
            payload = {
                "memories": [
                    {
                        "topic_slug": "database-and-sql",
                        "title": "WAL timeout",
                        "claim": f"Use busy_timeout=5000 (leaked {SYNTH_SECRET})",
                        "confidence": 0.9,
                        "refs": ["S1"],
                        "tags": ["sqlite"],
                    }
                ]
            }
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=20, total_tokens=30),
            )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    batch = [
        {
            "source": "sqlite",
            "session_id": "raw_private_session_id_999",
            "directory": "/private/local/workspace/dir",
            "time_range": ["", ""],
            "text": f"Inbound secret {SYNTH_SECRET}",
            "title": f"DB {SYNTH_SECRET}",
        }
    ]
    res = DISTILL.distill_batch(fake_client, "demo-chat", "B001", batch, max_retries=0)
    assert res["status"] == "ok"
    outbound_prompt = captured_messages[0][1]["content"]
    assert SYNTH_SECRET not in outbound_prompt
    assert "raw_private_session_id_999" not in outbound_prompt
    assert "/private/local/workspace/dir" not in outbound_prompt
    assert "[REDACTED:" in outbound_prompt
    assert res["memories"][0]["source_session_ids"] == ["raw_private_session_id_999"]
    assert SYNTH_SECRET not in res["memories"][0]["claim"]
    assert "[REDACTED:" in res["memories"][0]["claim"]


def test_dedup_joint_redaction_and_custom_seed_topics(tmp_path: Path) -> None:
    seed_file = tmp_path / "topics.md"
    seed_file.write_text("- `custom-topic` : Custom engineering topic", encoding="utf-8")
    loaded = DEDUP.load_seed_topics(seed_file)
    assert "custom-topic" in loaded

    # Verify existing refs loader handles optional vault + multiple existing JSONLs
    vault_dir = tmp_path / "vault"
    (vault_dir / "semantic").mkdir(parents=True)
    (vault_dir / "semantic" / "facts.jsonl").write_text(
        json.dumps({"fact_id": "f1", "topic_slug": "database-and-sql", "title": "WAL", "l0_summary": "Use WAL mode"}),
        encoding="utf-8",
    )
    ext_jsonl = tmp_path / "baseline.jsonl"
    ext_jsonl.write_text(
        json.dumps({"dedup_id": "E1", "topic_slug": "shell-and-encoding", "title": "BOM", "claim": "Use UTF-8 BOM for PS 5.1"}),
        encoding="utf-8",
    )
    refs = DEDUP.load_existing_refs(vault_dir=vault_dir, existing_jsonls=[ext_jsonl])
    ref_ids = {r["ref_id"] for r in refs}
    assert "vault:f1" in ref_ids
    assert "existing:baseline:E1" in ref_ids

    # Verify outbound + return redaction in call_json_llm
    seen_outbound = []

    class _FakeCompletions:
        def create(self, **kwargs):
            seen_outbound.append(kwargs["messages"][1]["content"])
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({"echo": SYNTH_SECRET})))],
                usage=SimpleNamespace(prompt_tokens=5, completion_tokens=5),
            )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    ledger = DEDUP.TokenLedger()
    parsed = DEDUP.call_json_llm(fake_client, "demo-chat", "sys", f"secret {SYNTH_SECRET}", ledger, max_retries=0)
    assert SYNTH_SECRET not in seen_outbound[0]
    assert "[REDACTED:" in seen_outbound[0]
    assert SYNTH_SECRET not in parsed["echo"]
    assert "[REDACTED:" in parsed["echo"]
