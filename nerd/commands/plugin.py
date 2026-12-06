"""``nerd plugin doctor`` and ``nerd image``: ShapeMapper image and binary readiness."""

from __future__ import annotations

import enum
import time
from pathlib import Path
from typing import Optional

import typer

from nerd.commands.common import JSON_OPTION, command_context, emit_summary, failure_summary
from nerd.configuration import resolve_config
from nerd.project import ProjectContext
from nerd.reporting.summary import ArtifactReference, TaskIssue, TaskSummary

plugin_app = typer.Typer(no_args_is_help=True, help="Advanced scientific plugin maintenance.")
plugin_doctor_app = typer.Typer(no_args_is_help=True, help="Check plugin readiness.")
image_app = typer.Typer(no_args_is_help=True, help="Inspect and prepare immutable tool images.")
plugin_app.add_typer(plugin_doctor_app, name="doctor")


class ContainerPlugin(str, enum.Enum):
    shapemapper = "shapemapper"


# ---------------------------------------------------------------------------
# Plugin and image readiness
# ---------------------------------------------------------------------------
def _container_cli_context(
    config_path: Path,
    profile_name: Optional[str],
    context: Optional[ProjectContext] = None,
    allow_native: bool = False,
):
    """Resolve (spec, profile, tool_cfg); spec is None for native configs when allowed."""
    from nerd.containers import container_requested, shapemapper_container_spec
    from nerd.scheduler.profiles import load_executor_profile

    cfg, _ = resolve_config(config_path, context=context, executor=profile_name)
    block = cfg.get("mut_count") or {}
    if str(block.get("plugin", "shapemapper")).lower() != "shapemapper":
        raise ValueError("This command requires the ShapeMapper mut_count plugin.")
    tool_cfg = block.get("tool") or {}
    if not container_requested(tool_cfg):
        if allow_native:
            return None, load_executor_profile(cfg, profile_name), tool_cfg
        raise ValueError("ShapeMapper is configured for native/custom execution; no image is required.")
    return shapemapper_container_spec(tool_cfg), load_executor_profile(cfg, profile_name), tool_cfg


_NATIVE_SHAPEMAPPER_HINT = (
    "Install ShapeMapper on the execution host or set mut_count.tool.bin to its full path; "
    "to use the published container instead, remove tool.bin or set tool.execution: container."
)


def _show_readiness(result) -> None:
    typer.echo("execution_host: %s" % result.execution_host)
    typer.echo("executor: %s (%s)" % (result.profile, result.executor_type))
    for check in result.checks:
        typer.echo("%s  %s: %s" % ("OK" if check["ok"] else "NOT READY", check["name"], check["message"]))
    typer.echo("ready: %s" % ("yes" if result.ready else "no"))


def _readiness_summary(result, spec, workflow: str) -> TaskSummary:
    passed = sum(1 for check in result.checks if check["ok"])
    failures = [TaskIssue("container_" + str(check["name"]), str(check["message"]))
                for check in result.checks if not check["ok"]]
    runtime = result.runtime
    if spec is None:  # native ShapeMapper binary; no image involved
        return TaskSummary(
            status="success" if result.ready else "failed", workflow=workflow,
            counts={"attempted": len(result.checks), "succeeded": passed,
                    "failed": len(result.checks) - passed, "skipped": 0,
                    "checks_total": len(result.checks), "checks_passed": passed},
            metrics={"execution_host": result.execution_host, "executor": result.profile,
                     "executor_type": result.executor_type, "execution": "native"},
            failures=[TaskIssue("native_" + str(check["name"]), str(check["message"]))
                      for check in result.checks if not check["ok"]],
            next_actions=([_NATIVE_SHAPEMAPPER_HINT] if not result.ready else []),
        )
    return TaskSummary(
        status="success" if result.ready else "failed", workflow=workflow,
        engine=runtime.command if runtime else None,
        version=runtime.version if runtime else None,
        counts={"attempted": len(result.checks), "succeeded": passed,
                "failed": len(result.checks) - passed, "skipped": 0,
                "checks_total": len(result.checks), "checks_passed": passed},
        metrics={"execution_host": result.execution_host, "architecture": result.architecture,
                 "executor": result.profile, "executor_type": result.executor_type,
                 "oci_reference": spec.oci_reference, "image_digest": spec.digest,
                 "sif_checksum": result.sif_checksum},
        failures=failures,
        artifacts=([ArtifactReference("sif", str(result.sif_path), exists=True)] if result.sif_path else []),
        next_actions=(["nerd image prepare shapemapper CONFIG"] if not result.ready else []),
    )


def _inspect_shapemapper(
    config_path: Path,
    profile: Optional[str],
    json_output: bool = False,
    context: Optional[ProjectContext] = None,
    allow_native: bool = False,
) -> None:
    from nerd.containers import inspect_container, inspect_native
    from nerd.pipeline.plugins.mutcount.shapemapper import ShapeMapperPlugin

    try:
        spec, executor_profile, tool_cfg = _container_cli_context(config_path, profile, context,
                                                                  allow_native=allow_native)
        if spec is None:
            binary = str(tool_cfg.get("bin") or ShapeMapperPlugin.default_binary())
            result = inspect_native(binary, executor_profile)
        else:
            result = inspect_container(spec, executor_profile, tool_cfg)
        if json_output:
            emit_summary(_readiness_summary(result, spec, "container_inspect"), True)
        else:
            if spec is None:
                typer.echo("execution: native (%s)" % binary)
            _show_readiness(result)
            if spec is None and not result.ready:
                typer.echo("hint: %s" % _NATIVE_SHAPEMAPPER_HINT, err=True)
        if not result.ready:
            raise typer.Exit(code=1)
    except typer.Exit:
        raise
    except Exception as exc:
        if json_output:
            emit_summary(failure_summary("container_inspect", exc, started=time.monotonic()), True)
        else:
            typer.echo("Inspection failed: %s" % exc, err=True)
        raise typer.Exit(code=1)


def _prepare_shapemapper(
    config_path: Path,
    profile: Optional[str],
    json_output: bool = False,
    context: Optional[ProjectContext] = None,
) -> None:
    from nerd.containers import prepare_container

    try:
        spec, executor_profile, tool_cfg = _container_cli_context(config_path, profile, context)
        result = prepare_container(spec, executor_profile, tool_cfg)
        if json_output:
            emit_summary(_readiness_summary(result, spec, "container_prepare"), True)
        else:
            _show_readiness(result)
            typer.echo("sif: %s" % result.sif_path)
            typer.echo("sif_sha256: %s" % result.sif_checksum)
    except Exception as exc:
        if json_output:
            emit_summary(failure_summary("container_prepare", exc, started=time.monotonic()), True)
        else:
            typer.echo("Preparation failed: %s" % exc, err=True)
        raise typer.Exit(code=1)


_CONFIG_FILE = typer.Argument(..., exists=True, file_okay=True, dir_okay=False, readable=True,
                              resolve_path=True, help="ShapeMapper run configuration file.")


@plugin_doctor_app.command("shapemapper")
def plugin_doctor_shapemapper(
    ctx: typer.Context,
    config_path: Path = _CONFIG_FILE,
    profile: Optional[str] = typer.Option(None, "--profile", "-p", help="Executor profile."),
    json_output: bool = JSON_OPTION,
):
    """Check ShapeMapper runtime and immutable-image (or native binary) readiness."""
    _inspect_shapemapper(config_path, profile, json_output, command_context(ctx), allow_native=True)


@image_app.command("inspect")
def image_inspect(
    ctx: typer.Context,
    plugin: ContainerPlugin = typer.Argument(..., help="Containerized plugin."),
    config_path: Path = _CONFIG_FILE,
    profile: Optional[str] = typer.Option(None, "--profile", "-p", help="Executor profile."),
    json_output: bool = JSON_OPTION,
):
    """Inspect an immutable plugin image without preparing it."""
    _inspect_shapemapper(config_path, profile, json_output, command_context(ctx))


@image_app.command("prepare")
def image_prepare(
    ctx: typer.Context,
    plugin: ContainerPlugin = typer.Argument(..., help="Containerized plugin."),
    config_path: Path = _CONFIG_FILE,
    profile: Optional[str] = typer.Option(None, "--profile", "-p", help="Executor profile."),
    json_output: bool = JSON_OPTION,
):
    """Prepare and smoke-test an immutable plugin image."""
    _prepare_shapemapper(config_path, profile, json_output, command_context(ctx))
