"""``nerd results``: list and show results; pick, reject or unpick your own."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import typer
from rich.console import Console
from rich.table import Table

from nerd.commands.common import JSON_OPTION, PROJECT_OPTION, fail, invocation, project_option, set_json_logging
from nerd.commands.common import usage_error, workflow_arg

#: JSON schema of `nerd results list|pick|reject|unpick --json` and `nerd results show --json`.
RESULTS_SCHEMA_VERSION = "1.0"

results_app = typer.Typer(
    no_args_is_help=True,
    help="List and show results (everyone's); pick, reject or unpick your own.",
)


def _result_ids(values: Optional[List[str]]) -> List[str]:
    from nerd.services.common import names

    found = names(values)
    for value in found:
        if not value.startswith("res_"):
            usage_error("%r is not a result ID; result IDs look like res_0193..." % value,
                        "`nerd results list` shows result IDs.")
    return found


def _console(ctx: typer.Context) -> Console:
    return Console(no_color=bool(invocation(ctx).get("no_color", False)))


def _echo_json(payload: Mapping[str, Any]) -> None:
    typer.echo(json.dumps(dict(payload), indent=2, ensure_ascii=False, default=str))


def _version(row: Mapping[str, Any]) -> str:
    if row["latest_version"] and row["version"] != row["latest_version"]:
        return "v%s of %s" % (row["version"], row["latest_version"])
    return "v%s" % row["version"]


@results_app.command("list")
def results_list(
    ctx: typer.Context,
    step: Optional[str] = typer.Option(None, "--step", help="Only this step's results."),
    group: Optional[str] = typer.Option(
        None, "--group", help="A reaction group's results (label or grp_ ID): its own, its samples' and those "
                              "that use it."),
    sample: Optional[str] = typer.Option(
        None, "--sample", help="A sample's results (name or smp_ ID) and those that use it."),
    subject: Optional[str] = typer.Option(
        None, "--subject", help="Results whose subject has this ID or label (a sample, group, NMR reaction or "
                                "series key)."),
    all_versions: bool = typer.Option(
        False, "--all-versions", help="Every version, not only each person's most recent per subject."),
    person: Optional[str] = typer.Option(None, "--person", metavar="NETID", help="Only this person's results."),
    project: Optional[Path] = PROJECT_OPTION,
    json_output: bool = JSON_OPTION,
):
    """List results: by default each person's most recent version per subject."""
    from nerd.services import results

    name = workflow_arg(step)
    if json_output:
        set_json_logging(ctx)
    try:
        rows = results.list_results(project_option(ctx, project), step=name, group=group, sample=sample,
                                    subject=subject, all_versions=all_versions, person=person)
    except (Exception, SystemExit) as exc:
        fail(ctx, "List failed", exc)
    if json_output:
        _echo_json({"schema_version": RESULTS_SCHEMA_VERSION, "results": rows})
        return
    if not rows:
        typer.echo("No results%s." % (" match" if any((step, group, sample, subject, person)) else " yet"))
        return
    table = Table(box=None, pad_edge=False, header_style="bold")
    for column in ("RESULT", "STEP", "SUBJECT", "PERSON", "VERSION", "STATUS", "PICK", "CREATED"):
        table.add_column(column, no_wrap=column in ("RESULT", "CREATED"))
    for row in rows:
        status = str(row["status"])
        if row["qc_fail"] or row["qc_warn"]:
            status += " (QC %s)" % ("fail" if row["qc_fail"] else "warn")
        table.add_row(row["result_id"], row["step"], str(row["subject_label"] or row["subject_id"]),
                      row["person"], _version(row), status, str(row["pick"] or "-"),
                      str(row["created_at"] or "")[:19].replace("T", " "))
    _console(ctx).print(table)


def _settings_line(settings: Any, limit: int = 8) -> str:
    if not isinstance(settings, Mapping):
        return str(settings)
    shown = ["%s=%s" % (key, json.dumps(value, ensure_ascii=False, default=str) if not isinstance(value, str)
                        else value)
             for key, value in settings.items() if not isinstance(value, (dict, list)) and value is not None]
    nested = [key for key, value in settings.items() if isinstance(value, (dict, list)) and value]
    text = ", ".join(shown[:limit]) + (", ..." if len(shown) > limit else "")
    if nested:
        text += ("; " if text else "") + "also " + ", ".join(nested)
    return text or "-"


def _use_line(use: Mapping[str, Any]) -> str:
    what = "%s %s" % (use["used_kind"].replace("_", " "), use["used_label"] or use["used_id"])
    if use["used_kind"] == "result":
        what = "%s %s v%s by %s (%s)" % (use["used_step"], use["used_label"] or "?", use["used_version"],
                                         use["used_person"], use["used_id"])
    role = " [%s]" % use["role"] if use["role"] else ""
    return what + role + ("" if use["resolved"] else "  (not found)")


def render_result(data: Mapping[str, Any]) -> List[str]:
    """``nerd results show`` as lines of text."""
    rows: List[Any] = [
        ("Subject", "%s %s (%s)" % (str(data["subject_kind"]).replace("_", " "), data["subject_label"],
                                    data["subject_id"])),
        ("Person", data["person"]),
        ("Version", "%s%s" % (_version(data), ", the one reads use" if data["is_latest"] else "")),
        ("Status", str(data["status"]) + (": %s" % data["message"] if data["message"] else "")),
        ("Pick", "%s (%s)" % (data["pick"], data["picked_at"]) if data["pick"] else "-"),
        ("Created", data["created_at"]),
        ("Settings", _settings_line(data["settings"])),
    ]
    lines = ["Result %s · %s" % (data["result_id"], data["step"]), ""]
    width = max(len(key) for key, _ in rows)
    lines += ["%-*s  %s" % (width, key, value) for key, value in rows]
    uses = data["uses"]
    lines += ["", "Uses (%d)" % len(uses)] + ["  %s" % _use_line(use) for use in uses[:20]]
    if len(uses) > 20:
        lines.append("  ... and %d more (--json lists them all)" % (len(uses) - 20))
    if data["used_by"]:
        lines += ["", "Used by (%d)" % len(data["used_by"])]
        lines += ["  %s %s v%s by %s" % (u["step"], u["result_id"], u["version"], u["person"])
                  for u in data["used_by"][:20]]
    checks = data["qc"]
    if checks:
        tally: Dict[str, int] = {}
        for check in checks:
            tally[check["status"]] = tally.get(check["status"], 0) + 1
        lines += ["", "QC " + " · ".join("%s %s" % (count, status) for status, count in sorted(tally.items()))]
        lines += ["  %s %s%s: %s" % (c["status"], c["check_name"], " (%s)" % c["item"] if c["item"] else "",
                                     c["message"] or c["observed_numeric"] or c["observed_text"])
                  for c in checks if c["status"] in ("warn", "fail")]
    task = data["task"]
    lines.append("")
    if task:
        lines.append("Task       %s (%s, label %s)" % (task["task_id"], task["state"], task["label"]))
        lines.append("Run dir    %s" % task["run_dir"])
        if task.get("report_html"):
            lines.append("Report     %s" % task["report_html"])
    else:
        lines.append("Task       none recorded")
    return lines


@results_app.command("show")
def results_show(
    ctx: typer.Context,
    result_id: str = typer.Argument(..., metavar="RES_ID", show_default=False, help="Result ID (res_...)."),
    project: Optional[Path] = PROJECT_OPTION,
    json_output: bool = JSON_OPTION,
):
    """Show a result: status, what it uses, its settings, pick, run directory and report."""
    from nerd.services import results

    (result_id,) = _result_ids([result_id]) or [result_id]
    if json_output:
        set_json_logging(ctx)
    try:
        data = results.show_result(project_option(ctx, project), result_id)
    except (Exception, SystemExit) as exc:
        fail(ctx, "Show failed", exc)
    if json_output:
        _echo_json(dict(data, schema_version=RESULTS_SCHEMA_VERSION))
        return
    for line in render_result(data):
        typer.echo(line)


def _pick_command(name: str, help_text: str):
    def command(
        ctx: typer.Context,
        result_ids: List[str] = typer.Argument(..., metavar="RES_ID...", show_default=False,
                                               help="Result IDs (res_...)."),
        project: Optional[Path] = PROJECT_OPTION,
        json_output: bool = JSON_OPTION,
    ):
        from nerd.services import results

        wanted = _result_ids(result_ids)
        if json_output:
            set_json_logging(ctx)
        try:
            rows = results.set_picks(wanted, results.PICKS[name], project=project_option(ctx, project))
        except (Exception, SystemExit) as exc:
            fail(ctx, "%s failed" % name.title(), exc)
        if json_output:
            _echo_json({"schema_version": RESULTS_SCHEMA_VERSION, "results": rows})
            return
        done = {"pick": "picked", "reject": "rejected", "unpick": "unpicked"}[name]
        for row in rows:
            typer.echo("%s %s (%s %s %s)" % (done, row["result_id"], row["step"], row["subject_label"],
                                             _version(row)))

    command.__name__ = "results_%s" % name
    command.__doc__ = help_text
    results_app.command(name)(command)
    return command


results_pick = _pick_command("pick", "Mark your results picked.")
results_reject = _pick_command("reject", "Mark your results rejected.")
results_unpick = _pick_command("unpick", "Clear your results' pick or reject mark.")


__all__ = ["results_app", "render_result", "RESULTS_SCHEMA_VERSION"]
