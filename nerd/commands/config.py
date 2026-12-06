"""``nerd config``: create, validate and inspect configs (``config where`` is in nerd.settings)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

import typer
import yaml

from nerd.commands.common import JSON_OPTION, command_context, workflow_arg
from nerd.configuration import redact, resolve_config, resolved_view, validate_config, write_template
from nerd.errors import NerdUserError
from nerd.project import ContextResolutionError

config_app = typer.Typer(no_args_is_help=True, help="Create, validate, and inspect analysis configs.")

_CONFIG_ERRORS = (ContextResolutionError, NerdUserError, TypeError, ValueError, OSError, yaml.YAMLError)


@config_app.command("validate")
def config_validate(
    ctx: typer.Context,
    file: Path = typer.Argument(..., exists=True, file_okay=True, dir_okay=False, readable=True, resolve_path=True),
    workflow: Optional[str] = typer.Option(None, "--workflow", help="Expected workflow."),
    project: Optional[Path] = typer.Option(None, "--experiment", help="Experiment root or experiment.toml."),
    json_output: bool = JSON_OPTION,
):
    """Validate an analysis config, its input files and sheets, without writing anything."""
    name = workflow_arg(workflow)
    try:
        cfg, project_cfg = resolve_config(file, context=command_context(ctx, project))
        warnings: List[str] = []
        chosen = validate_config(cfg, workflow=name, warnings=warnings)
        payload = {
            "schema_version": "1.0", "status": "valid", "workflow": chosen,
            "config_file": str(cfg.source_path),
            "experiment": project_cfg.name if project_cfg else None,
            "warnings": warnings,
        }
        if json_output:
            typer.echo(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            for warning in warnings:
                typer.echo("warning: %s" % warning, err=True)
            typer.echo("Valid configuration: %s (%s)" % (cfg.source_path, chosen))
    except _CONFIG_ERRORS as exc:
        if json_output:
            typer.echo(json.dumps({
                "schema_version": "1.0", "status": "invalid", "errors": [str(exc)]
            }, indent=2, ensure_ascii=False))
        else:
            typer.echo("Configuration invalid: %s" % exc, err=True)
            if getattr(exc, "hint", None):
                typer.echo("hint: %s" % exc.hint, err=True)
        raise typer.Exit(code=1)


@config_app.command("show")
def config_show(
    ctx: typer.Context,
    file: Path = typer.Argument(..., exists=True, file_okay=True, dir_okay=False, readable=True, resolve_path=True),
    resolved: bool = typer.Option(False, "--resolved", help="Show experiment defaults and resolved paths."),
    workflow: Optional[str] = typer.Option(None, "--workflow", help="Expected workflow."),
    project: Optional[Path] = typer.Option(None, "--experiment", help="Experiment root or experiment.toml."),
    json_output: bool = JSON_OPTION,
):
    """Show authored or fully resolved config without changing the experiment."""
    name = workflow_arg(workflow)
    try:
        cfg, project_cfg = resolve_config(file, context=command_context(ctx, project))
        chosen = validate_config(cfg, workflow=name, check_inputs=False)
        payload = resolved_view(cfg, project_cfg, chosen) if resolved else redact(cfg.hash_data)
        if json_output:
            typer.echo(json.dumps(payload, indent=2, ensure_ascii=False))
        elif not resolved:
            typer.echo(yaml.safe_dump(payload, sort_keys=False), nl=False)
        else:
            typer.echo("experiment: %s" % (payload["experiment"]["name"] or "-"))
            typer.echo("experiment_root: %s" % (payload["experiment"]["root"] or "-"))
            typer.echo("inputs_store: %s" % (payload.get("inputs_store") or "-"))
            typer.echo("results_file: %s" % (payload.get("results_file") or "-"))
            typer.echo("output_directory: %s" % payload["output_directory"])
            typer.echo("config_base: %s" % payload["config_base"])
            typer.echo("workflow: %s" % payload["workflow"])
            typer.echo("task_label: %s" % payload["task_label"])
            typer.echo("executor: %s (%s)" % (payload["executor"]["name"], payload["executor"]["type"]))
            typer.echo("plugin: %s" % (payload["plugin"] or "-"))
            typer.echo("engine: %s" % (payload["engine"] or "-"))
            typer.echo("resolved_input_paths:")
            typer.echo(yaml.safe_dump(payload["resolved_input_paths"], sort_keys=False), nl=False)
            typer.echo("configured_values:")
            typer.echo(yaml.safe_dump(payload["configured"], sort_keys=False), nl=False)
            typer.echo("inherited_defaults:")
            typer.echo(yaml.safe_dump(payload["inherited_defaults"], sort_keys=False), nl=False)
    except _CONFIG_ERRORS as exc:
        if json_output:
            typer.echo(json.dumps({
                "schema_version": "1.0", "status": "invalid", "errors": [str(exc)]
            }, indent=2, ensure_ascii=False))
        else:
            typer.echo("Configuration show failed: %s" % exc, err=True)
        raise typer.Exit(code=1)


@config_app.command("init")
def config_init(
    workflow: str = typer.Argument(..., help="Workflow starter to generate."),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="YAML output path."),
):
    """Generate a safe starter YAML and, for create, a companion sample CSV."""
    name = workflow_arg(workflow)
    destination = output or Path("%s.yaml" % name)
    try:
        written, companion = write_template(name, destination)
        cfg, _ = resolve_config(written)
        validate_config(cfg, workflow=name, check_inputs=False)
        typer.echo("config: %s" % written)
        if companion:
            typer.echo("sample_sheet: %s" % companion)
        typer.echo("next: nerd config validate %s" % written)
    except _CONFIG_ERRORS as exc:
        typer.echo("Config initialization failed: %s" % exc, err=True)
        raise typer.Exit(code=1)
