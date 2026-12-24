from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
import uuid
from datetime import timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent_memory.config import load_config
from agent_memory.git_vault import ensure_vault_git_repo, get_head_commit, snapshot_vault
from agent_memory.locking import (
    LockOrderError,
    LockTimeoutError,
    acquire_db_lock,
    acquire_maintenance_lock,
    acquire_tick_lock,
    acquire_vault_lock,
)
from agent_memory.power import PowerState, compute_idle_ms, get_power_state
from agent_memory.schema import EmbeddingFingerprint, parse_utc_iso, utc_now_iso
from agent_memory.security import SecretDetectedError, assert_safe_for_vault, scan_and_guard


@pytest.fixture
def tmp_path(request: pytest.FixtureRequest) -> Path:
    base = Path(__file__).parent / '.stage0_tmp'
    path = base / f'{request.node.name}-{uuid.uuid4().hex}'
    path.mkdir(parents=True, exist_ok=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)
        try:
            base.rmdir()
        except OSError:
            pass


def test_schema_fingerprint_tables_and_utc_timestamp() -> None:
    fingerprint = EmbeddingFingerprint(
        model_id='embed-model', provider='local', target_dim=384, supports_mrl=True
    )
    equivalent = EmbeddingFingerprint(
        model_id='embed-model', provider='local', target_dim=384, supports_mrl=True
    )
    assert fingerprint.fingerprint_id == equivalent.fingerprint_id
    assert fingerprint.short_hash == equivalent.short_hash
    assert fingerprint.table_name('primary') == f'vec_p_{fingerprint.short_hash}'
    assert fingerprint.table_name('offline_fallback').startswith('vec_f_')
    assert fingerprint.table_name('archive').startswith('vec_a_')

    timestamp = utc_now_iso()
    parsed = parse_utc_iso(timestamp)
    assert timestamp.endswith('Z')
    assert parsed.tzinfo == timezone.utc


def test_config_paths_defaults_and_cpu_provider_guard(tmp_path: Path) -> None:
    cfg = load_config(tmp_path, load_dotenv_file=False)
    assert cfg.paths.root_dir == tmp_path.resolve()
    assert cfg.paths.vault_dir == tmp_path.resolve() / 'vault'
    assert cfg.fallback_embed.provider == 'CPUExecutionProvider'
    assert cfg.primary_embed.to_fingerprint().table_name('primary').startswith('vec_p_')

    config_path = tmp_path / 'config.toml'
    config_path.write_text(
        '[embedder.offline_fallback]\nprovider = "CUDAExecutionProvider"\n',
        encoding='utf-8',
    )
    with pytest.raises(ValueError, match='CPUExecutionProvider'):
        load_config(tmp_path, load_dotenv_file=False)


def test_git_vault_initial_snapshot_and_clean_noop(tmp_path: Path) -> None:
    cfg = load_config(tmp_path, load_dotenv_file=False)
    assert ensure_vault_git_repo(cfg) is True
    initial = get_head_commit(cfg)
    assert initial is not None

    note = cfg.paths.vault_dir / 'episodic' / 'stage0-note.md'
    note.parent.mkdir(parents=True, exist_ok=True)
    note.write_text('stable memory content\n', encoding='utf-8', newline='\n')
    committed = snapshot_vault(cfg, 'test: add memory note')
    assert committed is not None and committed != initial
    assert get_head_commit(cfg) == committed
    assert snapshot_vault(cfg, 'test: clean no-op') == committed


@pytest.mark.parametrize(
    'secret',
    [
        'sk-' + 'Ab9_' * 8,
        'AIza' + 'aB3dEfGhIjKlMnOpQrStUvWxYz012345',
        'ghp_' + 'AbCd1234' * 5,
        'github_pat_' + 'AbCd1234' * 5,
        'gho_' + 'AbCd1234' * 5,
        'ghs_' + 'AbCd1234' * 5,
        'xoxb-1234567890-ABCDEFG',
        'AKIA' + 'A1B2C3D4E5F6G7H8',
        'password=notactuallysecret',
        'MEMORY_API_KEY=real-looking-secret-value',
        'Bearer abcDEF0123456789._-abcDEF',
        '-----BEGIN RSA PRIVATE KEY-----\nprivate-key-material\n-----END RSA PRIVATE KEY-----',
    ],
)
def test_security_blocks_and_redacts_real_looking_secrets(secret: str) -> None:
    result = scan_and_guard('safe text ' + secret + ' trailing')
    assert result.allowed is False
    assert result.findings
    assert '[REDACTED:' in result.sanitized_text
    assert secret not in result.sanitized_text
    assert all(secret not in finding.matched_preview for finding in result.findings)
    assert all(finding.severity in ('high', 'medium') for finding in result.findings)

    redacted = scan_and_guard(secret, mode='redact')
    assert redacted.allowed is True
    assert '[REDACTED:' in redacted.sanitized_text
    with pytest.raises(SecretDetectedError) as exc_info:
        assert_safe_for_vault(secret)
    assert exc_info.value.findings


def test_security_allows_names_empty_values_paths_and_placeholders() -> None:
    harmless = '\n'.join(
        [
            'MEMORY_API_KEY',
            'MEMORY_API_KEY=',
            'data/ai-token.txt',
            '<YOUR_API_KEY>',
            'your-api-key-here',
            'sk-xxxx',
            'sk-' + 'x' * 24,
            '***',
            'api_key=YOUR_API_KEY',
        ]
    )
    result = scan_and_guard(harmless)
    assert result.allowed is True
    assert result.findings == []
    assert result.sanitized_text == harmless


def test_security_assignment_preview_is_masked() -> None:
    raw = 'password=example-secret-value-9274'
    finding = scan_and_guard(raw).findings[0]
    assert finding.matched_preview != raw
    assert 'example-secret-value-9274' not in finding.matched_preview
    assert finding.matched_preview.endswith('9274')


def test_compute_idle_ms_wraparound() -> None:
    assert compute_idle_ms(0x00000020, 0xFFFFFFF0) == 0x30
    assert compute_idle_ms(500, 250) == 250
    assert compute_idle_ms(0xFFFFFFFF, 0) == 0xFFFFFFFF


def test_live_power_state_sanity() -> None:
    if os.name != 'nt':
        pytest.skip('Windows power APIs are only available on Windows')
    state = get_power_state()
    assert isinstance(state, PowerState)
    assert state.on_ac in (True, False, None)
    assert state.battery_percent is None or 0 <= state.battery_percent <= 100
    if state.session_interactive:
        assert state.idle_seconds is not None and state.idle_seconds >= 0
    else:
        assert state.idle_seconds is None


def _mock_power_apis(monkeypatch: pytest.MonkeyPatch, *, session_id: int, last_input_ok: bool) -> None:
    def get_power_status(pointer: object) -> int:
        status = pointer._obj
        status.ACLineStatus = 1
        status.BatteryLifePercent = 255
        return 1

    def get_session(_process_id: int, pointer: object) -> int:
        pointer._obj.value = session_id
        return 1

    def get_last_input(pointer: object) -> int:
        if last_input_ok:
            pointer._obj.dwTime = 1234
        return int(last_input_ok)

    kernel = SimpleNamespace(
        GetSystemPowerStatus=get_power_status,
        GetCurrentProcessId=lambda: 99,
        ProcessIdToSessionId=get_session,
        GetTickCount=lambda: 5000,
    )
    user = SimpleNamespace(GetLastInputInfo=get_last_input)
    monkeypatch.setattr(ctypes, 'windll', SimpleNamespace(kernel32=kernel, user32=user), raising=False)


def test_power_idle_failure_does_not_lose_ac_state(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_power_apis(monkeypatch, session_id=0, last_input_ok=True)
    session_zero = get_power_state()
    assert session_zero.on_ac is True
    assert session_zero.battery_percent is None
    assert session_zero.session_interactive is False
    assert session_zero.idle_seconds is None
    assert 'Session 0' in (session_zero.error or '')

    _mock_power_apis(monkeypatch, session_id=3, last_input_ok=False)
    failed_last_input = get_power_state()
    assert failed_last_input.on_ac is True
    assert failed_last_input.session_interactive is False
    assert failed_last_input.idle_seconds is None
    assert 'GetLastInputInfo failed' in (failed_last_input.error or '')


def test_lock_reentrancy_and_hierarchy(tmp_path: Path) -> None:
    locks = tmp_path / 'locks'
    with acquire_maintenance_lock(locks):
        with acquire_maintenance_lock(locks):
            with acquire_vault_lock(locks):
                with acquire_vault_lock(locks):
                    with acquire_db_lock(locks):
                        pass
    with acquire_db_lock(locks):
        with pytest.raises(LockOrderError):
            with acquire_vault_lock(locks):
                pass


def test_tick_lock_is_nonblocking_and_ordered(tmp_path: Path) -> None:
    locks = tmp_path / 'locks'
    with acquire_tick_lock(locks):
        with acquire_vault_lock(locks):
            pass
    with acquire_vault_lock(locks):
        with pytest.raises(LockOrderError):
            with acquire_tick_lock(locks):
                pass


def test_lock_timeout_and_cross_process_handoff(tmp_path: Path) -> None:
    locks = tmp_path / 'locks'
    child_code = '\n'.join(
        [
            'import sys',
            'from pathlib import Path',
            'from agent_memory.locking import acquire_vault_lock, LockTimeoutError',
            'p = Path(sys.argv[1])',
            'try:',
            '    with acquire_vault_lock(p, timeout_s=0.25):',
            '        print("ACQUIRED", flush=True)',
            'except LockTimeoutError:',
            '    print("TIMEOUT", flush=True)',
        ]
    )
    env = os.environ.copy()
    src_path = str(Path(__file__).resolve().parents[1] / 'src')
    env['PYTHONPATH'] = src_path + os.pathsep + env.get('PYTHONPATH', '')

    with acquire_vault_lock(locks):
        blocked = subprocess.run(
            [sys.executable, '-c', child_code, str(locks)],
            capture_output=True,
            text=True,
            encoding='utf-8',
            env=env,
            timeout=10,
        )
        assert blocked.returncode == 0, blocked.stderr
        assert blocked.stdout.strip() == 'TIMEOUT'

    handed_off = subprocess.run(
        [sys.executable, '-c', child_code, str(locks)],
        capture_output=True,
        text=True,
        encoding='utf-8',
        env=env,
        timeout=10,
    )
    assert handed_off.returncode == 0, handed_off.stderr
    assert handed_off.stdout.strip() == 'ACQUIRED'
