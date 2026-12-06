"""``nerd describe``: a workflow's config keys or an engine's options."""

from __future__ import annotations

import json
from typing import Dict, Optional

import typer

from nerd import specs
from nerd.commands.common import workflow_arg
from nerd.configuration import ConfigValidationError

WORKFLOW_SUMMARIES: Dict[str, str] = {name: spec.summary for name, spec in specs.WORKFLOW_SPECS.items()}


def describe(
    workflow: Optional[str] = typer.Argument(
        None, metavar="[WORKFLOW]", show_default=False,
        help="Workflow to describe; omit to list workflows and engines.",
    ),
    engine: Optional[str] = typer.Option(None, "--engine", help="Describe one engine or plugin's options."),
    json_output: bool = typer.Option(False, "--json", help="Write JSON Schema to stdout."),
):
    """Describe a workflow's config keys or an engine's options (JSON Schema with --json)."""
    name = workflow_arg(workflow)
    try:
        if name is not None and engine is not None:
            raise ConfigValidationError("Pass a WORKFLOW or --engine, not both.")
        if engine is not None:
            known = specs.engine_specs()
            if engine not in known:
                raise ConfigValidationError("Unknown engine %r.%s Available: %s." % (
                    engine, specs.suggest(engine, known), ", ".join(sorted(known))))
            schema = specs.engine_schema(engine)
        elif name is not None:
            schema = specs.workflow_schema(name)
        else:
            schema = None
    except ConfigValidationError as exc:
        typer.echo("Describe failed: %s" % exc, err=True)
        raise typer.Exit(code=1)
    if json_output:
        if schema is None:
            payload = {
                "schema_version": "1.0",
                "workflows": dict(WORKFLOW_SUMMARIES),
                "aliases": dict(specs.ALIASES),
                "engines": {item: family for item, (family, _) in specs.engine_specs().items()},
            }
        else:
            payload = schema
        typer.echo(json.dumps(payload, indent=2, ensure_ascii=False, default=str))
        return
    from nerd.specs import render

    if schema is None:
        typer.echo("Workflows:")
        for item, summary in WORKFLOW_SUMMARIES.items():
            typer.echo("  %s - %s" % (item, summary))
        typer.echo("Aliases: %s" % ", ".join("%s -> %s" % pair for pair in sorted(specs.ALIASES.items())))
        typer.echo("Engines and plugins:")
        for item, (family, cls) in specs.engine_specs().items():
            typer.echo("  %s (%s) - %s" % (item, family, specs.engine_summary(cls)))
        typer.echo("Run 'nerd describe WORKFLOW' or 'nerd describe --engine NAME'; add --json for JSON Schema.")
    elif engine is not None:
        family, cls = specs.engine_specs()[engine]
        typer.echo("\n".join(render._options_section(engine, cls, "#")).rstrip())
    else:
        typer.echo(render.render_workflow_doc(name).split("\n", 2)[2].rstrip())
