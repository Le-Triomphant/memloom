"""Local loopback Web console (`memloom web`) built strictly on the Python standard library.

Security invariants:
1. Loopback-only binding: rejects 0.0.0.0, ::, LAN IPs, and non-loopback hostnames.
2. DNS Rebinding defense: every request validates the HTTP `Host` header against loopback + bound port.
3. CSRF defense: every mutating request (POST/PUT/DELETE/PATCH) requires both a startup-random
   Session Token (`X-Memloom-Token`, verified in constant time) and a strict same-port loopback
   `Origin` (or `Referer`) header.
4. Zero secret / path leakage: plaintext API keys, raw `.env` contents, and host absolute paths
   are scrubbed from every API payload, error response, and server log line.
"""

from __future__ import annotations

import hmac
import ipaddress
import json
import os
import re
import secrets
import socket
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import parse_qs, unquote, urlsplit

from dotenv import dotenv_values

from agent_memory.config import load_config, resolve_root_dir
from agent_memory.config_wizard import (
    ClientFactory,
    ConfigUpdateRequest,
    ConfigValidationError,
    ConsolidatorUpdate,
    OfflineFallbackUpdate,
    PrimaryEmbedUpdate,
    SecretAction,
    apply_config_update,
    list_presets,
    probe_endpoints,
    read_config_summary,
    redact_secret_text,
)
from agent_memory.mcp_server import get_mcp_tools_schema_summary
from agent_memory.schema import normalize_scope, utc_now_iso
from agent_memory.security import scan_and_guard
from agent_memory.service import MemoryService
from agent_memory.tick import get_tick_health_alert, get_tick_state_summary, reset_tick_circuit
from agent_memory.web_ui import render_console_html

_MAX_REQUEST_BODY_BYTES = 256 * 1024
_ALLOWED_MODES = frozenset({"hybrid", "local", "fts"})
_ALLOWED_LAYERS = frozenset({"episodic", "semantic", "procedural", "working"})
_ALLOWED_LIFECYCLE = frozenset({"pin", "unpin", "archive", "unarchive"})
_ALLOWED_REVIEW_STATUS = frozenset({"pending", "approved", "rejected", "all"})
_ALLOWED_REVIEW_ACTIONS = frozenset({"approve", "reject"})

_ABS_WIN_PATH_RE = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:\\[^\s\"'<>|]+")
_ABS_POSIX_HOME_RE = re.compile(r"(?<![A-Za-z0-9_])/(?:Users|home|root|var|tmp|etc|opt|mnt)/[^\s\"'<>|]+")


def validate_loopback_host(host: str) -> str:
    """Validate that `host` resolves strictly to a local loopback address."""
    if not isinstance(host, str):
        raise ValueError("Host must be a string")
    cleaned = host.strip()
    if not cleaned:
        raise ValueError("Host must not be empty")
    if any(ch.isspace() or ord(ch) < 32 for ch in cleaned):
        raise ValueError("Host contains invalid whitespace or control characters")

    inner = cleaned[1:-1] if cleaned.startswith("[") and cleaned.endswith("]") else cleaned
    if inner.lower() == "localhost":
        return "localhost"

    try:
        addr = ipaddress.ip_address(inner)
    except ValueError as exc:
        raise ValueError(
            f"Refusing to bind to non-loopback host {host!r}; only loopback addresses "
            "(127.0.0.1, ::1, localhost) are permitted."
        ) from exc

    if not addr.is_loopback:
        raise ValueError(
            f"Refusing to bind to non-loopback address {host!r}; only loopback addresses "
            "(127.0.0.1, ::1, localhost) are permitted."
        )
    return str(addr)


def _is_loopback_hostname(hostname: str | None) -> bool:
    if not hostname:
        return False
    lowered = hostname.strip().lower()
    if lowered == "localhost":
        return True
    try:
        return ipaddress.ip_address(lowered).is_loopback
    except ValueError:
        return False


def _parse_host_header(raw_host: str | None) -> tuple[str, int | None] | None:
    if not raw_host or not isinstance(raw_host, str):
        return None
    cleaned = raw_host.strip()
    if not cleaned or any(ch.isspace() or ch in "/@\\" for ch in cleaned):
        return None
    if cleaned.startswith("["):
        end = cleaned.find("]")
        if end < 0:
            return None
        host_part = cleaned[1:end]
        rest = cleaned[end + 1 :]
        if not rest:
            return host_part, None
        if not rest.startswith(":"):
            return None
        try:
            return host_part, int(rest[1:])
        except ValueError:
            return None
    if ":" in cleaned:
        parts = cleaned.rsplit(":", 1)
        if ":" in parts[0]:
            # Unbracketed IPv6 literal without port.
            return cleaned, None
        try:
            return parts[0], int(parts[1])
        except ValueError:
            return None
    return cleaned, None


def is_allowed_host_header(raw_host: str | None, bound_port: int) -> bool:
    """Verify HTTP `Host` header is a loopback host matching the bound port."""
    parsed = _parse_host_header(raw_host)
    if parsed is None:
        return False
    hostname, port = parsed
    if not _is_loopback_hostname(hostname):
        return False
    effective_port = 80 if port is None else port
    return effective_port == bound_port


def is_allowed_origin_header(raw_origin: str | None, bound_port: int) -> bool:
    """Verify `Origin` (or `Referer`) header is an HTTP loopback origin matching the bound port."""
    if not raw_origin or not isinstance(raw_origin, str):
        return False
    cleaned = raw_origin.strip()
    if not cleaned or cleaned.lower() == "null":
        return False
    try:
        parsed = urlsplit(cleaned)
    except ValueError:
        return False
    if parsed.scheme.lower() != "http":
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    if not _is_loopback_hostname(parsed.hostname):
        return False
    try:
        port = parsed.port if parsed.port is not None else 80
    except ValueError:
        return False
    return port == bound_port


def _parse_bool_param(values: list[str] | None, *, default: bool = False) -> bool:
    if not values:
        return default
    raw = values[0].strip().lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off", ""}:
        return False
    raise ValueError(f"Invalid boolean query parameter value: {values[0]!r}")


def _collect_active_secrets(root_dir: Path, extra_secrets: list[str] | None = None) -> list[str]:
    secrets_set: set[str] = set()
    if extra_secrets:
        for val in extra_secrets:
            if val and val.strip():
                secrets_set.add(val.strip())

    env_path = root_dir / ".env"
    if env_path.is_file():
        try:
            for val in dotenv_values(env_path).values():
                if val and val.strip():
                    secrets_set.add(val.strip())
        except OSError:
            pass

    for env_key in ("MEMORY_API_KEY", "MEMORY_CONSOLIDATE_API_KEY"):
        val = os.environ.get(env_key, "").strip()
        if val:
            secrets_set.add(val)

    try:
        cfg = load_config(root_dir, load_dotenv_file=False)
        for env_key in (cfg.primary_embed.api_key_env, cfg.consolidator.api_key_env):
            val = os.environ.get(env_key, "").strip()
            if val:
                secrets_set.add(val)
    except Exception:
        pass

    return sorted(secrets_set, key=len, reverse=True)


def _sanitize_text(
    text: str,
    *,
    root_dir: Path,
    secrets_list: list[str],
) -> str:
    redacted = redact_secret_text(text, secrets_list)
    # Replace workspace root absolute path (both slash styles) with a safe logical placeholder.
    root_str = str(root_dir.resolve())
    for variant in {root_str, root_str.replace("\\", "/"), str(root_dir), str(root_dir).replace("\\", "/")}:
        if variant and len(variant) > 2:
            redacted = re.sub(re.escape(variant), "<memloom_home>", redacted, flags=re.IGNORECASE)
    redacted = redacted.replace("<memloom_home>\\", "<memloom_home>/")
    # Scrub any remaining stray host filesystem paths.
    redacted = _ABS_WIN_PATH_RE.sub("<path>", redacted)
    redacted = _ABS_POSIX_HOME_RE.sub("<path>", redacted)
    redacted = scan_and_guard(redacted, mode="redact").sanitized_text
    return redacted


def sanitize_payload(
    value: Any,
    *,
    root_dir: Path,
    secrets_list: list[str],
) -> Any:
    """Recursively scrub secrets and host absolute paths from JSON-serializable payloads."""
    if isinstance(value, str):
        return _sanitize_text(value, root_dir=root_dir, secrets_list=secrets_list)
    if isinstance(value, list):
        return [sanitize_payload(v, root_dir=root_dir, secrets_list=secrets_list) for v in value]
    if isinstance(value, tuple):
        return [sanitize_payload(v, root_dir=root_dir, secrets_list=secrets_list) for v in value]
    if isinstance(value, dict):
        return {
            str(k): sanitize_payload(v, root_dir=root_dir, secrets_list=secrets_list)
            for k, v in value.items()
        }
    return value


def _extract_submitted_secrets(payload: Mapping[str, Any]) -> list[str]:
    found: list[str] = []
    for section in ("primary_embed", "consolidator"):
        sec = payload.get(section)
        if isinstance(sec, Mapping):
            sec_obj = sec.get("secret")
            if isinstance(sec_obj, Mapping):
                val = sec_obj.get("value")
                if isinstance(val, str) and val.strip():
                    found.append(val.strip())
    return found


def _parse_secret_action(raw: Any) -> SecretAction:
    if raw is None:
        return SecretAction()
    if not isinstance(raw, Mapping):
        raise ConfigValidationError("secret must be an object with 'action' and optional 'value'")
    action = str(raw.get("action", "keep")).strip()
    value = raw.get("value")
    if value is not None and not isinstance(value, str):
        raise ConfigValidationError("secret.value must be a string")
    return SecretAction(action=action, value=value)  # type: ignore[arg-type]


def _parse_config_update_payload(payload: Mapping[str, Any]) -> tuple[ConfigUpdateRequest, bool]:
    if not isinstance(payload, Mapping):
        raise ConfigValidationError("Request body must be a JSON object")
    dry_run_raw = payload.get("dry_run", False)
    if not isinstance(dry_run_raw, bool):
        raise ConfigValidationError("dry_run must be a boolean")

    primary_upd: PrimaryEmbedUpdate | None = None
    raw_pe = payload.get("primary_embed")
    if raw_pe is not None:
        if not isinstance(raw_pe, Mapping):
            raise ConfigValidationError("primary_embed must be an object")
        primary_upd = PrimaryEmbedUpdate(
            provider=raw_pe.get("provider"),
            api_base=raw_pe.get("api_base"),
            model_id=raw_pe.get("model_id"),
            target_dim=raw_pe.get("target_dim"),
            supports_mrl=raw_pe.get("supports_mrl"),
            batch_size=raw_pe.get("batch_size"),
            timeout_s=raw_pe.get("timeout_s"),
            api_key_env=raw_pe.get("api_key_env"),
            secret=_parse_secret_action(raw_pe.get("secret")),
        )

    cons_upd: ConsolidatorUpdate | None = None
    raw_co = payload.get("consolidator")
    if raw_co is not None:
        if not isinstance(raw_co, Mapping):
            raise ConfigValidationError("consolidator must be an object")
        cons_upd = ConsolidatorUpdate(
            api_base=raw_co.get("api_base"),
            model_id=raw_co.get("model_id"),
            timeout_s=raw_co.get("timeout_s"),
            batch_limit=raw_co.get("batch_limit"),
            min_batch_limit=raw_co.get("min_batch_limit"),
            adaptive_batch_shrink=raw_co.get("adaptive_batch_shrink"),
            api_key_env=raw_co.get("api_key_env"),
            secret=_parse_secret_action(raw_co.get("secret")),
        )

    fb_upd: OfflineFallbackUpdate | None = None
    raw_fb = payload.get("offline_fallback")
    if raw_fb is not None:
        if not isinstance(raw_fb, Mapping):
            raise ConfigValidationError("offline_fallback must be an object")
        model_dir = raw_fb.get("model_dir")
        if model_dir is not None:
            if not isinstance(model_dir, str):
                raise ConfigValidationError("offline_fallback.model_dir must be a string")
            cleaned_dir = model_dir.strip()
            if ".." in Path(cleaned_dir).parts or Path(cleaned_dir).is_absolute():
                raise ConfigValidationError(
                    "offline_fallback.model_dir must be a relative directory name without '..'"
                )
        fb_upd = OfflineFallbackUpdate(
            enabled=raw_fb.get("enabled"),
            model_dir=model_dir,
        )

    return (
        ConfigUpdateRequest(
            primary_embed=primary_upd,
            consolidator=cons_upd,
            offline_fallback=fb_upd,
        ),
        dry_run_raw,
    )


class _IPv6ThreadingHTTPServer(ThreadingHTTPServer):
    address_family = socket.AF_INET6


class MemloomWebServer:
    """Managed loopback-only ThreadingHTTPServer exposing the memloom Web console."""

    def __init__(
        self,
        root_dir: str | Path | None = None,
        *,
        host: str = "127.0.0.1",
        port: int = 8765,
        client_factory: ClientFactory | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self.host = validate_loopback_host(host)
        if not isinstance(port, int) or isinstance(port, bool) or not (0 <= port <= 65535):
            raise ValueError(f"Port must be an integer in 0..65535, got {port!r}")
        self.root_dir = resolve_root_dir(root_dir)
        self.token = secrets.token_urlsafe(32)
        self.client_factory = client_factory
        self._explicit_env = dict(env) if env is not None else None
        self._op_lock = threading.RLock()
        self._thread: threading.Thread | None = None

        is_ipv6 = ":" in self.host
        server_cls = _IPv6ThreadingHTTPServer if is_ipv6 else ThreadingHTTPServer
        handler_cls = self._build_handler_class()
        self._httpd = server_cls((self.host, port), handler_cls)
        self.bound_port = int(self._httpd.server_address[1])

    @property
    def url(self) -> str:
        display_host = f"[{self.host}]" if ":" in self.host else self.host
        return f"http://{display_host}:{self.bound_port}/"

    def start(self) -> None:
        """Start serving in a daemon background thread (used by tests and programmatic callers)."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.1},
            daemon=True,
            name="memloom-web-server",
        )
        self._thread.start()

    def serve_forever(self) -> None:
        """Block and serve HTTP requests until interrupted or stopped."""
        self._httpd.serve_forever(poll_interval=0.25)

    def stop(self) -> None:
        """Gracefully shut down and close the listening socket."""
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def __enter__(self) -> MemloomWebServer:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()

    def _effective_env(self) -> Mapping[str, str]:
        return os.environ if self._explicit_env is None else self._explicit_env

    def _load_cfg(self) -> Any:
        return load_config(self.root_dir, load_dotenv_file=self._explicit_env is None)

    def _sanitize(self, payload: Any, *, extra_secrets: list[str] | None = None) -> Any:
        secrets_list = _collect_active_secrets(self.root_dir, extra_secrets=extra_secrets)
        return sanitize_payload(payload, root_dir=self.root_dir, secrets_list=secrets_list)

    def _handle_health(self) -> dict[str, Any]:
        cfg = self._load_cfg()
        tick_state = get_tick_state_summary(cfg)
        tick_alert = get_tick_health_alert(cfg)
        if not cfg.paths.db_path.is_file():
            return {
                "ok": True,
                "initialized": False,
                "status": None,
                "doctor": None,
                "tick_state": tick_state,
                "tick_alert": tick_alert,
            }
        svc = MemoryService(cfg, read_only=True)
        try:
            mcp_schema_summary = get_mcp_tools_schema_summary(cfg, service=svc)
        except Exception as exc:
            mcp_schema_summary = {"ok": False, "error": str(exc)}
        snap = svc.status().model_dump(mode="json")
        doc = svc.doctor(
            mcp_schema_summary=mcp_schema_summary,
            tick_state_summary=tick_state,
        )
        return {
            "ok": True,
            "initialized": True,
            "status": snap,
            "doctor": doc,
            "tick_state": tick_state,
            "tick_alert": tick_alert,
        }

    def _handle_get_config(self) -> dict[str, Any]:
        summary = read_config_summary(self.root_dir, env=self._effective_env())
        return {
            "ok": True,
            "summary": summary.to_dict(),
            "presets": list_presets(),
        }

    def _handle_post_config(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        update_req, dry_run = _parse_config_update_payload(payload)
        with self._op_lock:
            result = apply_config_update(
                self.root_dir,
                update_req,
                dry_run=dry_run,
                env=self._effective_env(),
            )
        return {
            "ok": True,
            **result.to_dict(),
        }

    def _handle_probe_config(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        test_embed = bool(payload.get("test_embed", True))
        test_consolidator = bool(payload.get("test_consolidator", True))
        timeout_raw = payload.get("timeout_s", 15.0)
        if isinstance(timeout_raw, bool) or not isinstance(timeout_raw, (int, float)) or float(timeout_raw) <= 0:
            raise ConfigValidationError("timeout_s must be a positive number")
        timeout_s = min(float(timeout_raw), 120.0)
        report = probe_endpoints(
            self.root_dir,
            test_embed=test_embed,
            test_consolidator=test_consolidator,
            timeout_s=timeout_s,
            client_factory=self.client_factory,
            env=self._effective_env(),
        )
        return {
            "ok": True,
            **report.to_dict(),
        }

    def _handle_list_memories(self, qs: dict[str, list[str]]) -> dict[str, Any]:
        cfg = self._load_cfg()
        if not cfg.paths.db_path.is_file():
            return {"ok": True, "initialized": False, "mode_used": "browse", "items": [], "warnings": []}

        query = (qs.get("q", [""])[0] or "").strip()
        mode = (qs.get("mode", ["hybrid"])[0] or "hybrid").strip().lower()
        if mode not in _ALLOWED_MODES:
            raise ValueError(f"Unsupported mode {mode!r}; expected one of {sorted(_ALLOWED_MODES)}")

        layer_raw = (qs.get("layer", [""])[0] or "").strip().lower()
        layers: list[str] | None = None
        if layer_raw:
            if layer_raw not in _ALLOWED_LAYERS:
                raise ValueError(f"Unsupported layer {layer_raw!r}")
            layers = [layer_raw]

        scope_raw = (qs.get("scope", [""])[0] or "").strip()
        scope = normalize_scope(scope_raw) if scope_raw else None
        strict_scope = _parse_bool_param(qs.get("strict_scope"), default=False)
        include_archived = _parse_bool_param(qs.get("include_archived"), default=False)
        include_expired = _parse_bool_param(qs.get("include_expired"), default=False)
        top_k_raw = (qs.get("top_k", ["20"])[0] or "20").strip()
        try:
            top_k = max(1, min(100, int(top_k_raw)))
        except ValueError as exc:
            raise ValueError(f"Invalid top_k parameter: {top_k_raw!r}") from exc

        svc = MemoryService(cfg, read_only=True)
        if query:
            resp = svc.search_memory(
                query,
                top_k=top_k,
                layers=layers,
                mode=mode,
                record_usage=False,
                include_archived=include_archived,
                scope=scope,
                strict_scope=strict_scope,
                include_expired=include_expired,
            )
            items = []
            for hit in resp.hits:
                d = hit.model_dump(mode="json")
                d["procedural_rule"] = hit.layer == "procedural"
                d["badges"] = _build_item_badges(
                    local_only=bool(hit.local_only),
                    layer=str(hit.layer),
                    pinned=bool(hit.pinned),
                    status=str(hit.status),
                )
                items.append(d)
            return {
                "ok": True,
                "initialized": True,
                "query": query,
                "mode_used": resp.mode_used,
                "total_candidates": resp.total_candidates,
                "warnings": list(resp.warnings),
                "items": items,
            }

        # Empty query: browse items directly from store with identical filters.
        rows = svc.store.list_items_with_usage(layers=layers, read_only=True)
        now_iso = utc_now_iso()
        filtered: list[dict[str, Any]] = []
        for row in rows:
            status = str(row.get("status") or "")
            if not include_archived and status == "archived":
                continue
            if status == "superseded":
                continue
            row_scope = str(row.get("scope") or "global")
            if scope is not None:
                if strict_scope and row_scope != scope:
                    continue
                if not strict_scope and row_scope not in {scope, "global"}:
                    continue
            if not include_expired and row.get("valid_to"):
                if str(row["valid_to"]) < now_iso:
                    continue
            layer_val = str(row.get("layer") or "")
            local_only_val = bool(row.get("local_only"))
            pinned_val = bool(row.get("pinned"))
            trust_val = (
                "procedural_rule"
                if layer_val == "procedural"
                else str(row.get("trust_level") or "untrusted_memory")
            )
            filtered.append(
                {
                    "item_id": row.get("item_id") or row["id"],
                    "layer": layer_val,
                    "trust_level": trust_val,
                    "title": row.get("title") or "",
                    "l0_summary": row.get("l0_summary") or "",
                    "snippet": (row.get("l0_summary") or row.get("content") or "")[:240],
                    "tags": row.get("tags") or [],
                    "status": status,
                    "local_only": local_only_val,
                    "procedural_rule": layer_val == "procedural",
                    "pinned": pinned_val,
                    "scope": row_scope,
                    "valid_from": row.get("valid_from"),
                    "valid_to": row.get("valid_to"),
                    "created_at": row.get("created_at"),
                    "updated_at": row.get("updated_at"),
                    "badges": _build_item_badges(
                        local_only=local_only_val,
                        layer=layer_val,
                        pinned=pinned_val,
                        status=status,
                    ),
                }
            )
        filtered.sort(key=lambda r: str(r.get("updated_at") or r.get("created_at") or ""), reverse=True)
        return {
            "ok": True,
            "initialized": True,
            "query": "",
            "mode_used": "browse",
            "total_candidates": len(filtered),
            "warnings": [],
            "items": filtered[:top_k],
        }

    def _handle_get_memory(self, item_id: str) -> dict[str, Any] | None:
        cfg = self._load_cfg()
        if not cfg.paths.db_path.is_file():
            return None
        svc = MemoryService(cfg, read_only=True)
        item = svc.get_memory(item_id, include_raw=True)
        if item is None:
            return None
        layer_val = str(item.get("layer") or "")
        local_only_val = bool(item.get("local_only"))
        pinned_val = bool(item.get("pinned"))
        status_val = str(item.get("status") or "")
        enriched = dict(item)
        enriched["item_id"] = enriched.get("item_id") or enriched.get("id")
        enriched["local_only"] = local_only_val
        enriched["procedural_rule"] = layer_val == "procedural"
        enriched["badges"] = _build_item_badges(
            local_only=local_only_val,
            layer=layer_val,
            pinned=pinned_val,
            status=status_val,
        )
        return {"ok": True, "item": enriched}

    def _handle_memory_lifecycle(self, item_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        action = str(payload.get("action", "")).strip().lower()
        if action not in _ALLOWED_LIFECYCLE:
            raise ValueError(f"Unsupported lifecycle action {action!r}")
        reason = str(payload.get("reason", "") or "").strip()
        cfg = self._load_cfg()
        with self._op_lock:
            svc = MemoryService(cfg)
            result = svc.set_lifecycle(item_id, action, reason=reason, actor="web")  # type: ignore[arg-type]
        return {"ok": True, "result": result}

    def _handle_list_reviews(self, qs: dict[str, list[str]]) -> dict[str, Any]:
        cfg = self._load_cfg()
        if not cfg.paths.db_path.is_file():
            return {"ok": True, "initialized": False, "count": 0, "entries": []}
        status_raw = (qs.get("status", ["pending"])[0] or "pending").strip().lower()
        if status_raw not in _ALLOWED_REVIEW_STATUS:
            raise ValueError(f"Unsupported review status {status_raw!r}")
        status_arg = None if status_raw == "all" else status_raw
        svc = MemoryService(cfg, read_only=True)
        res = svc.review(status=status_arg)
        return {"ok": True, "initialized": True, **res}

    def _handle_review_decision(self, review_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        action = str(payload.get("action", "")).strip().lower()
        if action not in _ALLOWED_REVIEW_ACTIONS:
            raise ValueError(f"Unsupported review decision {action!r}; expected approve or reject")
        note = str(payload.get("note", "") or "").strip()
        cfg = self._load_cfg()
        with self._op_lock:
            svc = MemoryService(cfg)
            res = svc.review(
                action=action,  # type: ignore[arg-type]
                review_id=review_id,
                note=note,
                decided_by="web",
            )
        return {"ok": True, **res}

    def _handle_reset_circuit(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        reset_batch = bool(payload.get("reset_batch_limit", False))
        cfg = self._load_cfg()
        with self._op_lock:
            summary = reset_tick_circuit(cfg, reset_batch_limit=reset_batch)
        return {"ok": True, "tick_state": summary}

    def _build_handler_class(self) -> type[BaseHTTPRequestHandler]:
        server_ref = self

        class _ConsoleHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:
                # Suppress default stderr request logs to guarantee zero secret/token/path leakage.
                return

            def _send_bytes(
                self,
                status: int,
                body: bytes,
                *,
                content_type: str,
            ) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("X-Frame-Options", "DENY")
                self.send_header("Referrer-Policy", "no-referrer")
                self.send_header(
                    "Content-Security-Policy",
                    "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                    "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'",
                )
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)

            def _send_json(
                self,
                status: int,
                payload: Any,
                *,
                extra_secrets: list[str] | None = None,
            ) -> None:
                safe = server_ref._sanitize(payload, extra_secrets=extra_secrets)
                raw = json.dumps(safe, ensure_ascii=False, default=str).encode("utf-8")
                self._send_bytes(status, raw, content_type="application/json; charset=utf-8")

            def _verify_host(self) -> bool:
                host_hdr = self.headers.get("Host")
                if not is_allowed_host_header(host_hdr, server_ref.bound_port):
                    self._send_json(
                        HTTPStatus.FORBIDDEN,
                        {"ok": False, "error": "Forbidden: invalid Host header (loopback required)"},
                    )
                    return False
                return True

            def _verify_mutating_security(self) -> bool:
                if not self._verify_host():
                    return False

                origin_hdr = self.headers.get("Origin")
                referer_hdr = self.headers.get("Referer")
                origin_candidate = origin_hdr if origin_hdr is not None else referer_hdr
                if not is_allowed_origin_header(origin_candidate, server_ref.bound_port):
                    self._send_json(
                        HTTPStatus.FORBIDDEN,
                        {
                            "ok": False,
                            "error": "Forbidden: invalid or missing loopback Origin header",
                        },
                    )
                    return False

                provided_token = (self.headers.get("X-Memloom-Token") or "").strip()
                if not provided_token or not hmac.compare_digest(provided_token, server_ref.token):
                    self._send_json(
                        HTTPStatus.FORBIDDEN,
                        {"ok": False, "error": "Forbidden: invalid or missing session token"},
                    )
                    return False
                return True

            def _read_json_body(self) -> dict[str, Any]:
                length_raw = self.headers.get("Content-Length", "0").strip()
                try:
                    length = int(length_raw)
                except ValueError as exc:
                    raise ValueError("Invalid Content-Length header") from exc
                if length < 0:
                    raise ValueError("Negative Content-Length header")
                if length > _MAX_REQUEST_BODY_BYTES:
                    raise OverflowError("Request payload exceeds maximum allowed size")
                if length == 0:
                    return {}
                raw_bytes = self.rfile.read(length)
                try:
                    parsed = json.loads(raw_bytes.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise ValueError(f"Malformed JSON body: {exc}") from exc
                if not isinstance(parsed, dict):
                    raise ValueError("JSON body must be an object")
                return parsed

            def do_GET(self) -> None:
                if not self._verify_host():
                    return
                parsed = urlsplit(self.path)
                path = parsed.path
                qs = parse_qs(parsed.query, keep_blank_values=True)

                try:
                    if path in {"/", "/index.html"}:
                        page = render_console_html(csrf_token=server_ref.token).encode("utf-8")
                        self._send_bytes(HTTPStatus.OK, page, content_type="text/html; charset=utf-8")
                        return

                    if path == "/api/health":
                        self._send_json(HTTPStatus.OK, server_ref._handle_health())
                        return

                    if path == "/api/config":
                        self._send_json(HTTPStatus.OK, server_ref._handle_get_config())
                        return

                    if path == "/api/memories":
                        self._send_json(HTTPStatus.OK, server_ref._handle_list_memories(qs))
                        return

                    if path.startswith("/api/memories/"):
                        tail = path[len("/api/memories/") :]
                        if "/" in tail or not tail:
                            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found"})
                            return
                        item_id = unquote(tail)
                        res = server_ref._handle_get_memory(item_id)
                        if res is None:
                            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Memory item not found"})
                            return
                        self._send_json(HTTPStatus.OK, res)
                        return

                    if path == "/api/reviews":
                        self._send_json(HTTPStatus.OK, server_ref._handle_list_reviews(qs))
                        return

                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found"})
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                except Exception as exc:
                    self._send_json(
                        HTTPStatus.INTERNAL_SERVER_ERROR,
                        {"ok": False, "error": f"{type(exc).__name__}: {exc}"},
                    )

            def do_POST(self) -> None:
                if not self._verify_mutating_security():
                    return
                parsed = urlsplit(self.path)
                path = parsed.path
                extra_secrets: list[str] = []
                try:
                    body = self._read_json_body()
                    extra_secrets = _extract_submitted_secrets(body)

                    if path == "/api/config":
                        self._send_json(
                            HTTPStatus.OK,
                            server_ref._handle_post_config(body),
                            extra_secrets=extra_secrets,
                        )
                        return

                    if path == "/api/config/probe":
                        self._send_json(
                            HTTPStatus.OK,
                            server_ref._handle_probe_config(body),
                            extra_secrets=extra_secrets,
                        )
                        return

                    if path == "/api/tick/reset-circuit":
                        self._send_json(HTTPStatus.OK, server_ref._handle_reset_circuit(body))
                        return

                    if path.startswith("/api/memories/") and path.endswith("/lifecycle"):
                        inner = path[len("/api/memories/") : -len("/lifecycle")]
                        if not inner or "/" in inner:
                            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found"})
                            return
                        item_id = unquote(inner)
                        self._send_json(
                            HTTPStatus.OK,
                            server_ref._handle_memory_lifecycle(item_id, body),
                        )
                        return

                    if path.startswith("/api/reviews/") and path.endswith("/decision"):
                        inner = path[len("/api/reviews/") : -len("/decision")]
                        if not inner or "/" in inner:
                            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found"})
                            return
                        review_id = unquote(inner)
                        self._send_json(
                            HTTPStatus.OK,
                            server_ref._handle_review_decision(review_id, body),
                        )
                        return

                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found"})
                except OverflowError as exc:
                    self._send_json(
                        HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                        {"ok": False, "error": str(exc)},
                        extra_secrets=extra_secrets,
                    )
                except ConfigValidationError as exc:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"ok": False, "error": str(exc), "errors": list(exc.errors)},
                        extra_secrets=extra_secrets,
                    )
                except KeyError as exc:
                    self._send_json(
                        HTTPStatus.NOT_FOUND,
                        {"ok": False, "error": str(exc)},
                        extra_secrets=extra_secrets,
                    )
                except ValueError as exc:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"ok": False, "error": str(exc)},
                        extra_secrets=extra_secrets,
                    )
                except Exception as exc:
                    self._send_json(
                        HTTPStatus.INTERNAL_SERVER_ERROR,
                        {"ok": False, "error": f"{type(exc).__name__}: {exc}"},
                        extra_secrets=extra_secrets,
                    )

            def do_PUT(self) -> None:
                if not self._verify_mutating_security():
                    return
                self._send_json(HTTPStatus.METHOD_NOT_ALLOWED, {"ok": False, "error": "Method not allowed"})

            def do_DELETE(self) -> None:
                if not self._verify_mutating_security():
                    return
                self._send_json(HTTPStatus.METHOD_NOT_ALLOWED, {"ok": False, "error": "Method not allowed"})

            def do_PATCH(self) -> None:
                if not self._verify_mutating_security():
                    return
                self._send_json(HTTPStatus.METHOD_NOT_ALLOWED, {"ok": False, "error": "Method not allowed"})

        return _ConsoleHandler


def _build_item_badges(
    *,
    local_only: bool,
    layer: str,
    pinned: bool,
    status: str,
) -> list[str]:
    badges: list[str] = []
    if local_only:
        badges.append("local_only")
    if layer == "procedural":
        badges.append("procedural_rule")
    if pinned:
        badges.append("pinned")
    if status == "archived":
        badges.append("archived")
    return badges


def serve_web_console(
    root_dir: str | Path | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
) -> int:
    """Start the local loopback Web console and block until interrupted."""
    server = MemloomWebServer(root_dir=root_dir, host=host, port=port)
    print(f"memloom Web console listening at {server.url}")
    print("Bound strictly to loopback interface with per-session CSRF token protection.")
    print("Press Ctrl+C to stop.")
    if open_browser:
        try:
            webbrowser.open(server.url)
        except Exception:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
    return 0
