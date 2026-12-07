"""``nerd upgrade``: move a uv-installed nerd to the newest release (or another one)."""

from __future__ import annotations

import json
import shlex
from typing import Optional

import typer

from nerd import install as nerd_install
from nerd.commands.common import fail
from nerd.errors import NerdUserError


def upgrade(
    ctx: typer.Context,
    to: Optional[str] = typer.Option(
        None, "--to", metavar="REF",
        help="Install this release instead (a tag such as v0.3.1, or a branch); `latest` follows main again."),
    check: bool = typer.Option(False, "--check", help="Only say which version is installed and which is newest."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Show the uv command without running it."),
    json_output: bool = typer.Option(False, "--json", help="Write only JSON to stdout; uv's messages go to stderr."),
) -> None:
    """Upgrade nerd to the newest release, with uv (`nerd upgrade --check` only looks)."""
    here = nerd_install.detect()
    if check:
        ref = here.ref if to is None else (None if to == "latest" else to)
        newest = nerd_install.latest_version(ref, source=here.source if here.kind == "uv" else None)
        behind = bool(newest) and nerd_install.version_tuple(newest) > nerd_install.version_tuple(here.version)
        payload = {**here.to_dict(), "newest": newest, "upgrade_available": behind}
        if json_output:
            typer.echo(json.dumps(payload, indent=2))
            return
        typer.echo("installed: nerd %s (%s%s)" % (
            here.version, here.kind, ", pinned to %s" % here.ref if here.ref else ""))
        if newest:
            typer.echo("newest: %s" % newest)
        elif here.kind == "uv" and here.source and nerd_install.REPO not in here.source:
            typer.echo("newest: unknown (installed from %s)" % here.source)
        else:
            typer.echo("newest: unknown (could not reach GitHub)")
        if behind:
            typer.echo("next: nerd upgrade")
        return
    try:
        command = nerd_install.upgrade_command(here, to)
    except NerdUserError as exc:
        fail(ctx, "nerd upgrade", exc)
    if dry_run:
        if json_output:
            typer.echo(json.dumps({**here.to_dict(), "command": command}, indent=2))
        else:
            typer.echo(shlex.join(command))
        return
    if to is None and here.ref:
        typer.echo("This nerd is pinned to %s; `nerd upgrade --to latest` follows the newest release." % here.ref,
                   err=True)
    code = nerd_install.run_upgrade(command, quiet_stdout=json_output)
    now = nerd_install.installed_version(command[0]) if code == 0 else None
    if json_output:
        typer.echo(json.dumps({**here.to_dict(), "command": command, "exit_code": code,
                               "installed": now or here.version, "upgraded": bool(now and now != here.version)},
                              indent=2))
    if code != 0:
        typer.echo("nerd upgrade: uv exited with %d; nerd %s is still installed." % (code, here.version), err=True)
        raise typer.Exit(code=1)
    if json_output:
        return
    if now and now != here.version:
        typer.echo("nerd %s -> %s" % (here.version, now))
    else:
        typer.echo("nerd %s is the newest%s." % (now or here.version, " at %s" % here.ref if here.ref else ""))
