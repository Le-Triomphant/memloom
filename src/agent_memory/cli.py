"""Command-line management interface (`memloom` / `agent-memory`)."""

from __future__ import annotations

import argparse
import getpass
import json
import os
import sys
import warnings
from typing import Any, Callable

warnings.filterwarnings("ignore", category=SyntaxWarning)

from agent_memory.config import load_config
from agent_memory.config_wizard import (
    CONSOLIDATOR_PRESETS,
    EMBEDDING_PRESETS,
    ClientFactory,
    ConfigApplyResult,
    ConfigSummary,
    ConfigUpdateRequest,
    ConfigValidationError,
    ConsolidatorUpdate,
    OfflineFallbackUpdate,
    PrimaryEmbedUpdate,
    ProbeReport,
    SecretAction,
    apply_config_update,
    probe_endpoints,
    read_config_summary,
    validate_api_base,
    validate_env_var_name,
    validate_non_empty_text,
    validate_positive_int,
    validate_secret_value,
)
from agent_memory.git_vault import ensure_vault_git_repo
from agent_memory.importer import import_markdown_memory
from agent_memory.locking import acquire_vault_lock
from agent_memory.mcp_server import get_mcp_tools_schema_summary
from agent_memory.schema import normalize_scope, normalize_validity_timestamp
from agent_memory.service import DEFAULT_MAX_EMBED_ATTEMPTS, MemoryService
from agent_memory.tick import get_tick_state_summary, run_tick
from agent_memory.web_server import serve_web_console, validate_loopback_host


def _print_json(data: object) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2, default=str))


def _positive_int(raw: str) -> int:
    val = int(raw)
    if val < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return val


def _non_negative_int(raw: str) -> int:
    val = int(raw)
    if val < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return val


def _non_negative_float(raw: str) -> float:
    val = float(raw)
    if val < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return val


def _unit_interval_float(raw: str) -> float:
    val = float(raw)
    if not (0.0 <= val <= 1.0):
        raise argparse.ArgumentTypeError("must be in [0.0, 1.0]")
    return val


def _scope_arg(raw: str) -> str:
    try:
        return normalize_scope(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _timestamp_arg(raw: str) -> str:
    try:
        res = normalize_validity_timestamp(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    if res is None:
        raise argparse.ArgumentTypeError("must be a valid ISO-8601 date or timestamp")
    return res


def _positive_float(raw: str) -> float:
    val = float(raw)
    if val <= 0.0:
        raise argparse.ArgumentTypeError("must be > 0")
    return val


def _format_config_summary(summary: ConfigSummary) -> str:
    p = summary.primary_embed
    c = summary.consolidator
    f = summary.offline_fallback
    lines = [
        f"Root directory : {summary.root_dir}",
        f"config.toml    : {summary.config_path} ({'exists' if summary.config_exists else 'defaults'})",
        f".env           : {summary.env_path} ({'exists' if summary.env_exists else 'not created'})",
        f"vault/         : {'initialized' if summary.vault_initialized else 'not initialized'}",
        "",
        "[embedder.primary]",
        f"  provider     : {p.provider}",
        f"  api_base     : {p.api_base}",
        f"  model_id     : {p.model_id}",
        f"  target_dim   : {p.target_dim} (supports_mrl={p.supports_mrl})",
        f"  batch_size   : {p.batch_size}",
        f"  api_key_env  : {p.api_key_env} ({p.secret_masked}, source={p.secret_source})",
        "",
        "[consolidator]",
        f"  api_base     : {c.api_base}",
        f"  model_id     : {c.model_id}",
        f"  api_key_env  : {c.api_key_env} ({c.secret_masked}, source={c.secret_source})",
        "",
        "[embedder.offline_fallback] (CPU-only, never wakes discrete GPU)",
        f"  enabled      : {f.enabled}",
        f"  provider     : {f.provider}",
        f"  model_dir    : {f.model_dir} (under {f.models_dir}, present={f.model_path_exists})",
    ]
    return "\n".join(lines)


def _format_apply_preview(result: ConfigApplyResult) -> str:
    lines: list[str] = []
    if result.field_changes:
        lines.append("config.toml changes:")
        for ch in result.field_changes:
            lines.append(f"  [{ch.section}] {ch.key}: {ch.before!r} -> {ch.after!r}")
    else:
        lines.append("config.toml changes: (none)")

    if result.secret_changes:
        lines.append(".env secret changes (masked):")
        for sc in result.secret_changes:
            lines.append(
                f"  {sc.env_var} [{sc.action}]: {sc.before_masked} -> {sc.after_masked}"
            )
    else:
        lines.append(".env secret changes: (none)")
    return "\n".join(lines)


def _format_probe_report(report: ProbeReport) -> str:
    lines: list[str] = []
    if report.embed is not None:
        e = report.embed
        status = "OK" if e.ok else "FAIL"
        dim_info = f"dim={e.observed_dim}/{e.expected_dim}" if e.observed_dim is not None else f"expected_dim={e.expected_dim}"
        lat = f"{e.latency_ms:.1f} ms" if e.latency_ms is not None else "-"
        lines.append(f"[embedder.primary] {status} ({lat}, {dim_info}) {e.model_id} @ {e.api_base}")
        if e.warning:
            lines.append(f"  WARNING: {e.warning}")
        if e.error:
            lines.append(f"  ERROR: {e.error}")
    if report.consolidator is not None:
        c = report.consolidator
        status = "OK" if c.ok else "FAIL"
        lat = f"{c.latency_ms:.1f} ms" if c.latency_ms is not None else "-"
        lines.append(f"[consolidator] {status} ({lat}) {c.model_id} @ {c.api_base}")
        if c.error:
            lines.append(f"  ERROR: {c.error}")
    return "\n".join(lines)


def _prompt_text(
    input_fn: Callable[[str], str],
    print_fn: Callable[[str], None],
    label: str,
    default: str,
    validator: Callable[[str], Any] | None = None,
) -> Any:
    suffix = f" [{default}]" if default != "" else ""
    while True:
        raw = input_fn(f"{label}{suffix}: ").strip()
        candidate = raw if raw else default
        if validator is None:
            return candidate
        try:
            return validator(candidate)
        except ConfigValidationError as exc:
            print_fn(f"  Invalid value: {exc}")


def _prompt_bool(
    input_fn: Callable[[str], str],
    print_fn: Callable[[str], None],
    label: str,
    default: bool,
) -> bool:
    hint = "Y/n" if default else "y/N"
    while True:
        raw = input_fn(f"{label} [{hint}]: ").strip().lower()
        if not raw:
            return default
        if raw in {"y", "yes", "true", "1"}:
            return True
        if raw in {"n", "no", "false", "0"}:
            return False
        print_fn("  Please enter y or n.")


def _prompt_positive_int(
    input_fn: Callable[[str], str],
    print_fn: Callable[[str], None],
    label: str,
    default: int,
    field_name: str,
) -> int:
    while True:
        raw = input_fn(f"{label} [{default}]: ").strip()
        if not raw:
            return default
        try:
            return validate_positive_int(int(raw), field_name=field_name)
        except (ValueError, ConfigValidationError) as exc:
            print_fn(f"  Invalid value: {exc}")


def _prompt_secret(
    getpass_fn: Callable[[str], str],
    print_fn: Callable[[str], None],
    env_var: str,
    current_masked: str,
    requires_api_key: bool,
) -> SecretAction:
    note = "optional for local server" if not requires_api_key else "hidden input"
    while True:
        raw = getpass_fn(
            f"API key for {env_var} (current: {current_masked}; Enter=keep, '-'=clear; {note}): "
        )
        if raw == "":
            return SecretAction(action="keep")
        if raw == "-":
            return SecretAction(action="clear")
        try:
            validate_secret_value(raw, field_name=env_var)
            return SecretAction(action="set", value=raw)
        except ConfigValidationError as exc:
            print_fn(f"  Invalid value: {exc}")


def _build_non_interactive_request(args: argparse.Namespace) -> ConfigUpdateRequest:
    # Primary embedding update
    prim_fields: dict[str, Any] = {}
    if args.embed_preset:
        preset = EMBEDDING_PRESETS[args.embed_preset]
        prim_fields["provider"] = preset.provider
        if preset.api_base:
            prim_fields["api_base"] = preset.api_base
        if preset.model_id:
            prim_fields["model_id"] = preset.model_id
        prim_fields["target_dim"] = preset.target_dim
        prim_fields["supports_mrl"] = preset.supports_mrl
        prim_fields["batch_size"] = preset.default_batch_size
        prim_fields["api_key_env"] = preset.api_key_env

    if args.embed_base is not None:
        prim_fields["api_base"] = args.embed_base
    if args.embed_model is not None:
        prim_fields["model_id"] = args.embed_model
    if args.embed_dim is not None:
        prim_fields["target_dim"] = args.embed_dim
    if args.embed_mrl is not None:
        prim_fields["supports_mrl"] = args.embed_mrl
    if args.embed_batch_size is not None:
        prim_fields["batch_size"] = args.embed_batch_size
    if args.embed_key_env is not None:
        prim_fields["api_key_env"] = args.embed_key_env

    prim_secret = SecretAction(action="keep")
    if args.clear_embed_key and args.embed_key_from_env:
        raise ConfigValidationError("Cannot combine --clear-embed-key and --embed-key-from-env")
    if args.clear_embed_key:
        prim_secret = SecretAction(action="clear")
    elif args.embed_key_from_env:
        src_env = validate_env_var_name(args.embed_key_from_env, field_name="--embed-key-from-env")
        secret_val = os.environ.get(src_env, "")
        if not secret_val:
            raise ConfigValidationError(
                f"Environment variable '{src_env}' passed to --embed-key-from-env is unset or empty"
            )
        prim_secret = SecretAction(action="set", value=secret_val)

    prim_update = (
        PrimaryEmbedUpdate(**prim_fields, secret=prim_secret)
        if (prim_fields or prim_secret.action != "keep")
        else None
    )

    # Consolidator update
    cons_fields: dict[str, Any] = {}
    if args.consolidate_preset:
        c_preset = CONSOLIDATOR_PRESETS[args.consolidate_preset]
        if c_preset.api_base:
            cons_fields["api_base"] = c_preset.api_base
        if c_preset.model_id:
            cons_fields["model_id"] = c_preset.model_id
        cons_fields["api_key_env"] = c_preset.api_key_env

    if args.consolidate_base is not None:
        cons_fields["api_base"] = args.consolidate_base
    if args.consolidate_model is not None:
        cons_fields["model_id"] = args.consolidate_model
    if args.consolidate_key_env is not None:
        cons_fields["api_key_env"] = args.consolidate_key_env

    cons_secret = SecretAction(action="keep")
    if args.clear_consolidate_key and args.consolidate_key_from_env:
        raise ConfigValidationError(
            "Cannot combine --clear-consolidate-key and --consolidate-key-from-env"
        )
    if args.clear_consolidate_key:
        cons_secret = SecretAction(action="clear")
    elif args.consolidate_key_from_env:
        src_env = validate_env_var_name(
            args.consolidate_key_from_env, field_name="--consolidate-key-from-env"
        )
        secret_val = os.environ.get(src_env, "")
        if not secret_val:
            raise ConfigValidationError(
                f"Environment variable '{src_env}' passed to --consolidate-key-from-env is unset or empty"
            )
        cons_secret = SecretAction(action="set", value=secret_val)

    cons_update = (
        ConsolidatorUpdate(**cons_fields, secret=cons_secret)
        if (cons_fields or cons_secret.action != "keep")
        else None
    )

    # Offline fallback update
    fb_update = (
        OfflineFallbackUpdate(
            enabled=args.offline_enabled,
            model_dir=args.offline_model_dir,
        )
        if (args.offline_enabled is not None or args.offline_model_dir is not None)
        else None
    )

    return ConfigUpdateRequest(
        primary_embed=prim_update,
        consolidator=cons_update,
        offline_fallback=fb_update,
    )


def _run_configure_command(
    args: argparse.Namespace,
    *,
    input_fn: Callable[[str], str] = input,
    getpass_fn: Callable[[str], str] = getpass.getpass,
    print_fn: Callable[[str], None] = print,
    client_factory: ClientFactory | None = None,
) -> int:
    # 1. Read-only --show mode
    if args.show:
        summary = read_config_summary(args.root)
        probe_rep: ProbeReport | None = None
        if args.test:
            probe_rep = probe_endpoints(
                args.root,
                timeout_s=args.timeout,
                client_factory=client_factory,
            )
        if args.json:
            payload: dict[str, Any] = {"config": summary.to_dict()}
            if probe_rep is not None:
                payload["probe"] = probe_rep.to_dict()
            print_fn(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
        else:
            print_fn(_format_config_summary(summary))
            if probe_rep is not None:
                print_fn("")
                print_fn(_format_probe_report(probe_rep))
        if probe_rep is not None and not probe_rep.all_ok:
            return 1
        return 0

    # 2. Non-interactive automation mode
    if args.non_interactive:
        try:
            req = _build_non_interactive_request(args)
            result = apply_config_update(args.root, req, dry_run=args.dry_run)
        except ConfigValidationError as exc:
            if args.json:
                print_fn(json.dumps({"ok": False, "errors": exc.errors}, ensure_ascii=False, indent=2))
            else:
                print(f"Configuration validation error: {exc}", file=sys.stderr)
            return 2

        probe_rep = None
        if args.test and not args.dry_run:
            probe_rep = probe_endpoints(
                args.root,
                timeout_s=args.timeout,
                client_factory=client_factory,
            )

        if args.json:
            payload = result.to_dict()
            if probe_rep is not None:
                payload["probe"] = probe_rep.to_dict()
            print_fn(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
        else:
            mode_label = "DRY RUN (no files written)" if args.dry_run else "APPLIED"
            print_fn(f"memloom configure [{mode_label}] -> {result.root_dir}")
            print_fn(_format_apply_preview(result))
            if probe_rep is not None:
                print_fn("")
                print_fn(_format_probe_report(probe_rep))
            elif args.test and args.dry_run:
                print_fn("Skipped connectivity probe in --dry-run mode.")
            if not args.dry_run and not result.summary.vault_initialized:
                print_fn("Tip: vault/ is not initialized yet. Run 'memloom init' to initialize it.")
        if probe_rep is not None and not probe_rep.all_ok:
            return 1
        return 0

    # 3. Interactive wizard mode
    try:
        current = read_config_summary(args.root)
        print_fn(f"memloom interactive configuration wizard (root: {current.root_dir})")
        print_fn("Press Enter to keep the current/default value. Press Ctrl+C anytime to cancel.\n")

        # Step 1: Primary embedding endpoint
        print_fn("Step 1/5: Primary cloud/local embedding endpoint")
        emb_presets = list(EMBEDDING_PRESETS.values())
        print_fn(
            f"  0) Keep current ({current.primary_embed.provider} | "
            f"{current.primary_embed.model_id} @ {current.primary_embed.api_base})"
        )
        for idx, preset in enumerate(emb_presets, start=1):
            desc = f"{preset.model_id} ({preset.target_dim}d)" if preset.model_id else "enter manually"
            print_fn(f"  {idx}) {preset.label} [{preset.id}] - {desc}")

        while True:
            sel = input_fn(f"Select embedding preset [0-{len(emb_presets)}] [0]: ").strip()
            if sel == "" or sel == "0":
                emb_choice = 0
                break
            if sel.isdigit() and 1 <= int(sel) <= len(emb_presets):
                emb_choice = int(sel)
                break
            print_fn(f"  Please enter a number between 0 and {len(emb_presets)}.")

        if emb_choice == 0:
            prim_provider = current.primary_embed.provider
            prim_base = current.primary_embed.api_base
            prim_model = current.primary_embed.model_id
            prim_dim = current.primary_embed.target_dim
            prim_mrl = current.primary_embed.supports_mrl
            prim_batch = current.primary_embed.batch_size
            prim_key_env = current.primary_embed.api_key_env
            prim_secret = _prompt_secret(
                getpass_fn,
                print_fn,
                prim_key_env,
                current.primary_embed.secret_masked,
                requires_api_key=True,
            )
            prim_update: PrimaryEmbedUpdate | None = (
                PrimaryEmbedUpdate(secret=prim_secret) if prim_secret.action != "keep" else None
            )
        else:
            preset = emb_presets[emb_choice - 1]
            prim_provider = preset.provider
            default_base = preset.api_base or current.primary_embed.api_base
            default_model = preset.model_id or current.primary_embed.model_id
            prim_base = _prompt_text(
                input_fn,
                print_fn,
                "Embedding API base URL",
                default_base,
                lambda v: validate_api_base(v, field_name="primary.api_base"),
            )
            prim_model = _prompt_text(
                input_fn,
                print_fn,
                "Embedding model ID",
                default_model,
                lambda v: validate_non_empty_text(v, field_name="primary.model_id"),
            )
            prim_dim = _prompt_positive_int(
                input_fn,
                print_fn,
                "Target vector dimension",
                preset.target_dim,
                "primary.target_dim",
            )
            prim_mrl = _prompt_bool(
                input_fn,
                print_fn,
                "Does this model support MRL dimension truncation (supports_mrl)?",
                preset.supports_mrl,
            )
            prim_batch = preset.default_batch_size
            prim_key_env = _prompt_text(
                input_fn,
                print_fn,
                "Embedding API key env var name",
                preset.api_key_env,
                lambda v: validate_env_var_name(v, field_name="primary.api_key_env"),
            )
            prim_secret = _prompt_secret(
                getpass_fn,
                print_fn,
                prim_key_env,
                current.primary_embed.secret_masked
                if prim_key_env == current.primary_embed.api_key_env
                else "<not set>",
                requires_api_key=preset.requires_api_key,
            )
            prim_update = PrimaryEmbedUpdate(
                provider=prim_provider,
                api_base=prim_base,
                model_id=prim_model,
                target_dim=prim_dim,
                supports_mrl=prim_mrl,
                batch_size=prim_batch,
                api_key_env=prim_key_env,
                secret=prim_secret,
            )

        # Step 2: Sleep consolidation LLM endpoint
        print_fn("\nStep 2/5: Sleep consolidation LLM endpoint")
        cons_presets = list(CONSOLIDATOR_PRESETS.values())
        print_fn(
            f"  0) Keep current ({current.consolidator.model_id} @ {current.consolidator.api_base})"
        )
        print_fn(
            f"  1) Reuse primary embedding endpoint & API key ({prim_base}, {prim_key_env})"
        )
        for idx, c_preset in enumerate(cons_presets, start=2):
            desc = c_preset.model_id or "enter manually"
            print_fn(f"  {idx}) {c_preset.label} [{c_preset.id}] - {desc}")

        max_c_choice = len(cons_presets) + 1
        while True:
            sel = input_fn(f"Select consolidator preset [0-{max_c_choice}] [0]: ").strip()
            if sel == "" or sel == "0":
                cons_choice = 0
                break
            if sel.isdigit() and 1 <= int(sel) <= max_c_choice:
                cons_choice = int(sel)
                break
            print_fn(f"  Please enter a number between 0 and {max_c_choice}.")

        if cons_choice == 0:
            cons_key_env = current.consolidator.api_key_env
            if cons_key_env == prim_key_env and prim_secret.action != "keep":
                cons_secret = SecretAction(action="keep")
            else:
                cons_secret = _prompt_secret(
                    getpass_fn,
                    print_fn,
                    cons_key_env,
                    current.consolidator.secret_masked,
                    requires_api_key=True,
                )
            cons_update: ConsolidatorUpdate | None = (
                ConsolidatorUpdate(secret=cons_secret) if cons_secret.action != "keep" else None
            )
        elif cons_choice == 1:
            cons_model = _prompt_text(
                input_fn,
                print_fn,
                "Consolidator chat model ID",
                current.consolidator.model_id,
                lambda v: validate_non_empty_text(v, field_name="consolidator.model_id"),
            )
            print_fn(f"  Reusing api_base={prim_base} and api_key_env={prim_key_env}.")
            cons_update = ConsolidatorUpdate(
                api_base=prim_base,
                model_id=cons_model,
                api_key_env=prim_key_env,
                secret=SecretAction(action="keep"),
            )
        else:
            c_preset = cons_presets[cons_choice - 2]
            default_c_base = c_preset.api_base or current.consolidator.api_base
            default_c_model = c_preset.model_id or current.consolidator.model_id
            cons_base = _prompt_text(
                input_fn,
                print_fn,
                "Consolidator API base URL",
                default_c_base,
                lambda v: validate_api_base(v, field_name="consolidator.api_base"),
            )
            cons_model = _prompt_text(
                input_fn,
                print_fn,
                "Consolidator chat model ID",
                default_c_model,
                lambda v: validate_non_empty_text(v, field_name="consolidator.model_id"),
            )
            cons_key_env = _prompt_text(
                input_fn,
                print_fn,
                "Consolidator API key env var name",
                c_preset.api_key_env,
                lambda v: validate_env_var_name(v, field_name="consolidator.api_key_env"),
            )
            if cons_key_env == prim_key_env and prim_secret.action != "keep":
                print_fn(f"  Sharing API key with primary embedding env var '{prim_key_env}'.")
                cons_secret = SecretAction(action="keep")
            else:
                cons_secret = _prompt_secret(
                    getpass_fn,
                    print_fn,
                    cons_key_env,
                    current.consolidator.secret_masked
                    if cons_key_env == current.consolidator.api_key_env
                    else "<not set>",
                    requires_api_key=c_preset.requires_api_key,
                )
            cons_update = ConsolidatorUpdate(
                api_base=cons_base,
                model_id=cons_model,
                api_key_env=cons_key_env,
                secret=cons_secret,
            )

        # Step 3: Local offline CPU fallback
        print_fn("\nStep 3/5: Local offline CPU fallback embedding (CPU-only; never wakes discrete GPU)")
        fb_enabled = _prompt_bool(
            input_fn,
            print_fn,
            "Enable local offline CPU fallback embedding?",
            current.offline_fallback.enabled,
        )
        fb_model_dir = current.offline_fallback.model_dir
        if fb_enabled:
            fb_model_dir = _prompt_text(
                input_fn,
                print_fn,
                f"Local ONNX model directory name (under {current.offline_fallback.models_dir})",
                current.offline_fallback.model_dir,
                lambda v: validate_non_empty_text(v, field_name="offline_fallback.model_dir"),
            )
        fb_update = OfflineFallbackUpdate(enabled=fb_enabled, model_dir=fb_model_dir)

        req = ConfigUpdateRequest(
            primary_embed=prim_update,
            consolidator=cons_update,
            offline_fallback=fb_update,
        )

        # Step 4: Masked preview & confirmation
        print_fn("\nStep 4/5: Review masked changes")
        preview = apply_config_update(args.root, req, dry_run=True)
        print_fn(_format_apply_preview(preview))

        if args.dry_run:
            print_fn("\nDry-run mode enabled. No files were modified.")
            return 0

        if not preview.config_changed and not preview.env_changed:
            print_fn("\nNo configuration changes to write.")
            applied_result = preview
        else:
            confirm = _prompt_bool(
                input_fn,
                print_fn,
                "\nWrite these changes to config.toml and .env?",
                default=True,
            )
            if not confirm:
                print_fn("Cancelled. No files were modified.")
                return 0
            applied_result = apply_config_update(args.root, req, dry_run=False)
            print_fn(f"Saved configuration under {applied_result.root_dir}.")

        # Step 5: Optional connectivity test & vault initialization hint
        print_fn("\nStep 5/5: Connectivity test & workspace check")
        run_test = args.test or _prompt_bool(
            input_fn,
            print_fn,
            "Test endpoint connectivity now?",
            default=False,
        )
        if run_test:
            report = probe_endpoints(
                args.root,
                timeout_s=args.timeout,
                client_factory=client_factory,
            )
            print_fn(_format_probe_report(report))

        if not applied_result.summary.vault_initialized:
            init_now = _prompt_bool(
                input_fn,
                print_fn,
                "vault/ is not initialized yet. Run 'memloom init' now?",
                default=False,
            )
            if init_now:
                cfg = load_config(args.root)
                with acquire_vault_lock(cfg.paths.locks_dir):
                    ensure_vault_git_repo(cfg)
                MemoryService(cfg)
                print_fn(f"Initialized vault and SQLite index under {cfg.paths.root_dir}.")
            else:
                print_fn("Tip: run 'memloom init' when you are ready to initialize vault/ and SQLite.")
        return 0
    except (KeyboardInterrupt, EOFError):
        print_fn("\nAborted. No files were modified.")
        return 130


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="memloom", description="memloom - Local-first cross-Agent shared memory hub CLI")
    parser.add_argument("--root", default=None, help="Override MEMLOOM_HOME / AGENT_MEMORY_HOME root directory")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init", help="Initialize vault directories, local Git repo, and SQLite schema")

    p_cfg = sub.add_parser(
        "configure",
        aliases=["setup"],
        help="Configure embedding/consolidation endpoints and API keys (interactive or non-interactive)",
    )
    p_cfg.add_argument(
        "--show",
        action="store_true",
        help="Display current effective configuration and masked secret status (read-only)",
    )
    p_cfg.add_argument(
        "--non-interactive",
        action="store_true",
        help="Apply configuration flags without prompting on stdin",
    )
    p_cfg.add_argument(
        "--embed-preset",
        choices=list(EMBEDDING_PRESETS.keys()),
        default=None,
        help="Primary embedding provider preset",
    )
    p_cfg.add_argument("--embed-base", default=None, help="Primary embedding OpenAI-compatible API base URL")
    p_cfg.add_argument("--embed-model", default=None, help="Primary embedding model ID")
    p_cfg.add_argument("--embed-dim", type=_positive_int, default=None, help="Primary embedding target dimension")
    p_cfg.add_argument(
        "--embed-mrl",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Whether the primary embedding model supports MRL dimension truncation",
    )
    p_cfg.add_argument("--embed-batch-size", type=_positive_int, default=None, help="Primary embedding batch size")
    p_cfg.add_argument("--embed-key-env", default=None, help="Environment variable name for primary embedding API key")
    p_cfg.add_argument(
        "--embed-key-from-env",
        default=None,
        help="Read primary embedding API key from the named process env var and write to .env (avoids shell history leaks)",
    )
    p_cfg.add_argument(
        "--clear-embed-key",
        action="store_true",
        help="Explicitly clear the primary embedding API key in .env",
    )
    p_cfg.add_argument(
        "--consolidate-preset",
        choices=list(CONSOLIDATOR_PRESETS.keys()),
        default=None,
        help="Sleep consolidation LLM provider preset",
    )
    p_cfg.add_argument("--consolidate-base", default=None, help="Consolidator OpenAI-compatible API base URL")
    p_cfg.add_argument("--consolidate-model", default=None, help="Consolidator chat model ID")
    p_cfg.add_argument("--consolidate-key-env", default=None, help="Environment variable name for consolidator API key")
    p_cfg.add_argument(
        "--consolidate-key-from-env",
        default=None,
        help="Read consolidator API key from the named process env var and write to .env (avoids shell history leaks)",
    )
    p_cfg.add_argument(
        "--clear-consolidate-key",
        action="store_true",
        help="Explicitly clear the consolidator API key in .env",
    )
    p_cfg.add_argument(
        "--offline-enabled",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable local CPU-only offline fallback embedding",
    )
    p_cfg.add_argument("--offline-model-dir", default=None, help="Offline ONNX model directory name under models/")
    p_cfg.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview masked configuration changes without writing any files",
    )
    p_cfg.add_argument(
        "--test",
        action="store_true",
        help="Probe configured primary embedding and consolidation endpoints",
    )
    p_cfg.add_argument(
        "--timeout",
        type=_positive_float,
        default=15.0,
        help="Endpoint connectivity probe timeout in seconds (default: 15.0)",
    )
    p_cfg.add_argument("--json", action="store_true", help="Output structured JSON")

    p_write = sub.add_parser("write", help="Write a memory entry")
    p_write.add_argument("content", help="Memory body text")
    p_write.add_argument("--layer", default="episodic", choices=["working", "episodic", "semantic", "procedural"])
    p_write.add_argument("--title", default="")
    p_write.add_argument("--tags", nargs="*", default=[])
    p_write.add_argument("--agent", default="cli")
    p_write.add_argument("--topic", default=None)
    p_write.add_argument("--no-embed", action="store_true", help="Skip inline embedding and queue instead")
    p_write.add_argument(
        "--local-only",
        action="store_true",
        help="Privacy mode: index only on local CPU fallback + FTS5, never send to cloud APIs",
    )
    p_write.add_argument(
        "--pinned",
        action="store_true",
        help="Protect this memory from cold-zone decay and archival",
    )
    p_write.add_argument(
        "--scope",
        type=_scope_arg,
        default="global",
        help="Optional project/workspace scope (default: global)",
    )

    p_search = sub.add_parser("search", help="Search memories")
    p_search.add_argument("query", help="Search query")
    p_search.add_argument("--top-k", type=_positive_int, default=8)
    p_search.add_argument("--layers", nargs="*", default=None)
    p_search.add_argument("--budget", type=_positive_int, default=2000)
    p_search.add_argument("--mode", default="hybrid", choices=["hybrid", "local", "fts"])
    p_search.add_argument(
        "--include-archived",
        action="store_true",
        help="Include cold-zone soft-archived items in search results",
    )
    p_search.add_argument(
        "--scope",
        type=_scope_arg,
        default=None,
        help="Filter to scope + global (boosts exact scope matches)",
    )
    p_search.add_argument(
        "--strict-scope",
        action="store_true",
        help="Exclude global fallback when --scope is set",
    )
    p_search.add_argument(
        "--include-expired",
        action="store_true",
        help="Include expired or not-yet-valid semantic facts",
    )
    p_search.add_argument(
        "--as-of",
        type=_timestamp_arg,
        default=None,
        help="Evaluate semantic validity windows at an ISO-8601 date/timestamp",
    )

    p_get = sub.add_parser("get", help="Get full item by ID")
    p_get.add_argument("id")
    p_get.add_argument("--no-raw", action="store_true")

    p_embed = sub.add_parser("embed", help="Drain pending_embed queues")
    p_embed.add_argument("--limit", type=int, default=128)
    p_embed.add_argument("--ignore-power", action="store_true")

    p_cons = sub.add_parser("consolidate", help="Run sleep consolidation")
    p_cons.add_argument("--dry-run", action="store_true")
    p_cons.add_argument("--limit", type=int, default=50)

    p_tick = sub.add_parser("tick", help="Run short-lived maintenance tick")
    p_tick.add_argument("--force", action="store_true")

    p_rebuild = sub.add_parser("rebuild", help="Rebuild SQLite cache deterministically from vault/")
    p_rebuild.add_argument("--drop-vectors", action="store_true", help="Do not reuse cached vectors")

    p_imp = sub.add_parser("import-memory-md", help="Idempotently import a Markdown file (e.g. Memory.md)")
    p_imp.add_argument("path")
    p_imp.add_argument("--tags", nargs="*", default=[])

    p_exp = sub.add_parser(
        "export",
        help="Export a cross-OS portable Vault bundle (.zip or directory) without secrets or absolute paths",
    )
    p_exp.add_argument("output", help="Destination .zip file or directory path")
    exp_priv = p_exp.add_mutually_exclusive_group()
    exp_priv.add_argument(
        "--exclude-local-only",
        dest="exclude_local_only",
        action="store_true",
        default=True,
        help="Strictly exclude all local_only items and related records (default)",
    )
    exp_priv.add_argument(
        "--include-local-only",
        dest="exclude_local_only",
        action="store_false",
        help="Include local_only items for encrypted private machine migration",
    )
    p_exp.add_argument(
        "--format",
        dest="bundle_format",
        default="auto",
        choices=["auto", "zip", "dir"],
        help="Bundle format (default: auto based on .zip extension)",
    )
    p_exp.add_argument(
        "--redact-content-paths",
        action="store_true",
        help="Also redact embedded host absolute paths inside memory titles/bodies/claims",
    )

    p_bimp = sub.add_parser(
        "import",
        help="Verify checksums and idempotently import a portable Vault bundle",
    )
    p_bimp.add_argument("input", help="Source .zip bundle or exported directory path")
    p_bimp.add_argument(
        "--dry-run",
        action="store_true",
        help="Strictly read-only preview of checksum verification, imports, skips, and conflicts",
    )

    sub.add_parser("status", help="Show memory hub health, coverage, and power state")

    p_doc = sub.add_parser("doctor", help="Run comprehensive read-only health and integrity checks")
    p_doc.add_argument(
        "--max-attempts",
        type=_positive_int,
        default=DEFAULT_MAX_EMBED_ATTEMPTS,
        help="Dead-letter attempt threshold for pending_embed (>= 1)",
    )
    p_doc.add_argument(
        "--loose-objects-warn",
        type=_non_negative_int,
        default=500,
        help="Warn when vault/.git loose objects exceed this count (>= 0)",
    )
    p_doc.add_argument(
        "--wal-warn-mb",
        type=_non_negative_float,
        default=32.0,
        help="Warn when SQLite WAL size exceeds this MiB threshold (>= 0)",
    )
    p_doc.add_argument(
        "--strict",
        action="store_true",
        help="Treat warnings as failures (non-zero exit code)",
    )

    p_req = sub.add_parser(
        "requeue-dead-letters",
        help="Reset dead-lettered pending_embed rows (attempts >= max-attempts) for retry",
    )
    p_req.add_argument(
        "--role",
        default="all",
        choices=["all", "primary", "offline_fallback"],
        help="Embedding role to requeue",
    )
    p_req.add_argument(
        "--max-attempts",
        type=_positive_int,
        default=DEFAULT_MAX_EMBED_ATTEMPTS,
        help="Dead-letter attempt threshold (>= 1)",
    )
    p_req.add_argument("--dry-run", action="store_true", help="Report affected rows without modifying DB")

    p_rev = sub.add_parser("review", help="List or decide review_queue entries")
    p_rev.add_argument("--status", default="pending", choices=["pending", "approved", "rejected", "all"])
    p_rev.add_argument("--action", default=None, choices=["approve", "reject"])
    p_rev.add_argument("--id", default=None)
    p_rev.add_argument("--note", default="")

    p_arch = sub.add_parser(
        "archive-cold",
        help="Soft-archive stale, low-hit cold memories (never deletes Vault records)",
    )
    p_arch.add_argument("--dry-run", action="store_true", help="Report candidates without modifying Vault or DB")
    p_arch.add_argument("--min-age-days", type=_non_negative_float, default=None)
    p_arch.add_argument("--max-hit-count", type=_non_negative_int, default=None)
    p_arch.add_argument("--max-confidence", type=_unit_interval_float, default=None)
    p_arch.add_argument(
        "--no-raw-episodic",
        action="store_true",
        help="Exclude unsettled episodic/raw entries from cold-zone archival",
    )
    p_arch.add_argument("--layers", nargs="*", default=None, choices=["working", "episodic", "semantic", "procedural"])

    for cmd_name, cmd_help in (
        ("pin", "Pin a memory item so it is immune to cold-zone archival"),
        ("unpin", "Remove pin protection from a memory item"),
        ("archive", "Manually soft-archive an eligible memory item to the cold zone"),
        ("unarchive", "Restore a soft-archived memory item back to active search"),
    ):
        p_lc = sub.add_parser(cmd_name, help=cmd_help)
        p_lc.add_argument("id", help="Target memory item ID")
        p_lc.add_argument("--reason", default="", help="Optional audit reason")

    p_gc = sub.add_parser(
        "gc-vectors",
        help="List and safely garbage-collect unreferenced orphan vec_* tables and embed_models rows",
    )
    p_gc.add_argument("--dry-run", action="store_true", help="Strictly read-only preview of orphan vector spaces")
    p_gc.add_argument(
        "--force",
        action="store_true",
        help="Allow dropping same-role orphan tables even when active role coverage is < 100%",
    )

    p_maint = sub.add_parser(
        "maintain",
        help="Run low-frequency anti-bloat maintenance (archival, vault git gc, WAL checkpoint, VACUUM)",
    )
    p_maint.add_argument(
        "--dry-run",
        action="store_true",
        help="Strictly read-only preview of maintenance thresholds, power/disk gates, and planned actions",
    )
    p_maint.add_argument(
        "--force",
        action="store_true",
        help="Bypass weekly/monthly cooldown and bloat thresholds (disk headroom guard still applies)",
    )
    p_maint.add_argument(
        "--ignore-power",
        action="store_true",
        help="Bypass AC/battery power checks for manual runs",
    )
    arch_grp = p_maint.add_mutually_exclusive_group()
    arch_grp.add_argument(
        "--include-archival",
        action="store_true",
        help="Force-enable cold-zone archival for this run",
    )
    arch_grp.add_argument(
        "--no-archival",
        action="store_true",
        help="Skip cold-zone archival for this run",
    )

    p_web = sub.add_parser(
        "web",
        help="Start the local loopback Web console for configuration, memory browsing, reviews, and health",
    )
    p_web.add_argument(
        "--host",
        default="127.0.0.1",
        help="Loopback bind host (default: 127.0.0.1; non-loopback hosts are rejected)",
    )
    p_web.add_argument(
        "--port",
        type=_non_negative_int,
        default=8765,
        help="Local TCP port (default: 8765; 0 for ephemeral port)",
    )
    p_web.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the system web browser on startup",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    # Ensure UTF-8 stdout on Windows terminals/pipes.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command in {"configure", "setup"}:
        return _run_configure_command(args)

    if args.command == "web":
        try:
            validate_loopback_host(args.host)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
        if args.port > 65535:
            print("Error: --port must be in 0..65535", file=sys.stderr)
            return 2
        return serve_web_console(
            args.root,
            host=args.host,
            port=args.port,
            open_browser=not args.no_browser,
        )

    cfg = load_config(args.root)

    if args.command == "init":
        with acquire_vault_lock(cfg.paths.locks_dir):
            ensure_vault_git_repo(cfg)
        svc = MemoryService(cfg)
        _print_json({"initialized": True, "status": svc.status().model_dump(mode="json")})
        return 0

    if args.command == "doctor":
        svc = MemoryService(cfg, read_only=True)
        try:
            mcp_schema_summary = get_mcp_tools_schema_summary(cfg, service=svc)
        except Exception as exc:
            mcp_schema_summary = {"ok": False, "error": str(exc)}
        report = svc.doctor(
            max_attempts=args.max_attempts,
            loose_objects_warn_threshold=args.loose_objects_warn,
            wal_warn_mb=args.wal_warn_mb,
            mcp_schema_summary=mcp_schema_summary,
            tick_state_summary=get_tick_state_summary(cfg),
        )
        _print_json(report)
        if not report["ok"] or (args.strict and bool(report["warnings"])):
            return 1
        return 0

    if args.command == "archive-cold" and args.dry_run:
        svc = MemoryService(cfg, read_only=True)
        rep = svc.archive_cold(
            dry_run=True,
            min_age_days=args.min_age_days,
            max_hit_count=args.max_hit_count,
            max_confidence=args.max_confidence,
            include_raw_episodic=False if args.no_raw_episodic else None,
            layers=args.layers,
        )
        _print_json(rep.__dict__)
        return 0

    if args.command == "gc-vectors" and args.dry_run:
        svc = MemoryService(cfg, read_only=True)
        res = svc.gc_vectors(dry_run=True, force=args.force)
        _print_json(res)
        return 0

    if args.command == "maintain" and args.dry_run:
        svc = MemoryService(cfg, read_only=True)
        include_archival = (
            True if args.include_archival else (False if args.no_archival else None)
        )
        rep = svc.maintain(
            dry_run=True,
            force=args.force,
            respect_power=not args.ignore_power,
            include_archival=include_archival,
        )
        _print_json(rep.__dict__)
        return 0

    if args.command == "export":
        svc = MemoryService(cfg, read_only=True)
        rep = svc.export_bundle(
            args.output,
            exclude_local_only=args.exclude_local_only,
            bundle_format=args.bundle_format,
            redact_content_paths=args.redact_content_paths,
        )
        _print_json(rep.__dict__)
        return 0

    if args.command == "import" and args.dry_run:
        svc = MemoryService(cfg, read_only=True)
        rep = svc.import_bundle(args.input, dry_run=True)
        _print_json(rep.__dict__)
        return 0

    svc = MemoryService(cfg)

    if args.command == "write":
        res = svc.write_memory(
            args.content,
            layer=args.layer,
            title=args.title,
            tags=args.tags,
            source_agent=args.agent,
            topic_hint=args.topic,
            allow_embed_inline=not args.no_embed,
            local_only=args.local_only,
            pinned=args.pinned,
            scope=args.scope,
        )
        _print_json(res)
    elif args.command == "search":
        res = svc.search_memory(
            args.query,
            top_k=args.top_k,
            layers=args.layers,
            token_budget=args.budget,
            mode=args.mode,
            include_archived=args.include_archived,
            scope=args.scope,
            strict_scope=args.strict_scope,
            include_expired=args.include_expired,
            as_of=args.as_of,
        )
        _print_json(res.model_dump(mode="json"))
    elif args.command == "get":
        res = svc.get_memory(args.id, include_raw=not args.no_raw)
        _print_json(res or {"found": False, "id": args.id})
    elif args.command == "embed":
        rep = svc.drain_embeddings(limit_per_role=args.limit, respect_power=not args.ignore_power)
        _print_json(rep.__dict__)
    elif args.command == "consolidate":
        rep = svc.consolidate(dry_run=args.dry_run, limit=args.limit, trigger_reason="manual")
        _print_json(rep.__dict__)
    elif args.command == "tick":
        res = run_tick(cfg, force=args.force)
        _print_json(res.__dict__)
    elif args.command == "rebuild":
        rep = svc.rebuild(preserve_vectors=not args.drop_vectors)
        _print_json(rep.__dict__)
    elif args.command == "import-memory-md":
        rep = import_markdown_memory(cfg, args.path, extra_tags=args.tags)
        _print_json(rep.__dict__)
    elif args.command == "import":
        rep = svc.import_bundle(args.input, dry_run=False)
        _print_json(rep.__dict__)
    elif args.command == "status":
        _print_json(svc.status().model_dump(mode="json"))
    elif args.command == "requeue-dead-letters":
        res = svc.requeue_dead_letters(
            role=args.role,
            max_attempts=args.max_attempts,
            dry_run=args.dry_run,
        )
        _print_json(res)
    elif args.command == "review":
        res = svc.review(
            status=None if args.status == "all" else args.status,
            action=args.action,
            review_id=args.id,
            note=args.note,
        )
        _print_json(res)
    elif args.command == "archive-cold":
        rep = svc.archive_cold(
            dry_run=False,
            min_age_days=args.min_age_days,
            max_hit_count=args.max_hit_count,
            max_confidence=args.max_confidence,
            include_raw_episodic=False if args.no_raw_episodic else None,
            layers=args.layers,
        )
        _print_json(rep.__dict__)
    elif args.command in {"pin", "unpin", "archive", "unarchive"}:
        res = svc.set_lifecycle(
            args.id,
            args.command,
            reason=args.reason,
            actor="cli",
        )
        _print_json(res)
    elif args.command == "gc-vectors":
        res = svc.gc_vectors(dry_run=False, force=args.force)
        _print_json(res)
    elif args.command == "maintain":
        include_archival = (
            True if args.include_archival else (False if args.no_archival else None)
        )
        rep = svc.maintain(
            dry_run=False,
            force=args.force,
            respect_power=not args.ignore_power,
            include_archival=include_archival,
        )
        _print_json(rep.__dict__)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
