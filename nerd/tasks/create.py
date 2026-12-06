"""The create task: import a create config's inputs into the experiment's inputs store.

Only the experiment owner writes the inputs store, so only the owner may run
this task; its task record goes in the inputs store too (no results file is
involved). The config is read by :func:`nerd.inputs.read_create_config`
(the ``create:`` block's sections, each a list, a mapping or a sheet path,
and the ``nmr_create:`` block's reactions), and written by
:func:`nerd.inputs.create_inputs` in one transaction, or not at all.

``derived_samples`` rows are imported after the samples, by
:func:`nerd.inputs.import_derived_samples`, so a derived sample may name a
sample imported by the same config. Both imports are checked in a dry run
first, so an error in either writes nothing.

Task-level QC is 0.2's: ``group_time_points`` and ``group_untreated_controls``
for each reaction group the import touched, and ``fastq_missing_or_empty``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from nerd import qc
from nerd.errors import NerdUserError, NotOwnerError
from nerd.inputs import create_inputs, import_derived_samples, read_create_config
from nerd.inputs.issues import InputsReport, Issue
from nerd.reporting.summary import TaskIssue, TaskSummary
from nerd.steps.stores import netid_of
from nerd.tasks.base import StepTask, TaskRun, summarize
from nerd.specs.workflows import CreateOptions as CreateTaskOptions, WorkflowOptions as TaskOptions

#: Keys of a create block that configure the task, not inputs.
TASK_KEYS = ("qc", "check_files", "force", "force_run", "overwrite")
#: Issue codes that count toward ``fastq_missing_or_empty``.
FASTQ_CODES = ("missing_file", "empty_file")


class CreateTask(StepTask):
    workflow = "create"
    step = None
    records_role = "inputs"
    options: CreateTaskOptions

    def __init__(self, session, cfg: Mapping[str, Any], options: TaskOptions, *,
                 inputs: Optional[Mapping[str, Any]] = None, origin: Optional[Path] = None,
                 lab: Any = None) -> None:
        """``inputs`` replaces the config's sections (a sample sheet's rows); ``lab`` is create_inputs' lab."""
        super().__init__(session, cfg, options)
        self._inputs = dict(inputs) if inputs is not None else None
        self.origin = Path(origin) if origin is not None else getattr(cfg, "source_path", None)
        self.lab = lab
        self.report: Optional[InputsReport] = None
        self.derived_report = None

    # -- who and what ---------------------------------------------------------

    def check_owner(self) -> None:
        session = self.session
        if not session.is_owner:
            raise NotOwnerError(
                "Only the experiment owner (%s) can import inputs; you are %s."
                % (netid_of(session.owner), netid_of(session.person)),
                hint="Ask %s to run the create task, or record your results with the other tasks."
                     % netid_of(session.owner))

    def read_inputs(self) -> Tuple[Dict[str, Any], List[Any]]:
        """(sections for create_inputs, derived_samples rows)."""
        if self._inputs is not None:
            inputs = dict(self._inputs)
        elif self.origin is not None and Path(self.origin).is_file() and Path(self.origin).suffix in (".yaml", ".yml"):
            inputs = read_create_config(self.origin)
        else:
            inputs = {}
            for block in ("create", "nmr_create"):
                value = self.cfg.get(block) or {}
                if block == "nmr_create":
                    if value.get("reactions") is not None:
                        inputs["nmr_reactions"] = value["reactions"]
                else:
                    inputs.update(value)
        for key in TASK_KEYS:
            inputs.pop(key, None)
        derived = inputs.pop("derived_samples", None) or []
        if isinstance(derived, Mapping):
            derived = [derived]
        return inputs, list(derived)

    def _create(self, inputs: Mapping[str, Any], *, dry_run: bool) -> InputsReport:
        session = self.session
        executors = session.project.executors if session.project is not None else None
        return create_inputs(session.inputs_store, inputs, owner=session.owner, project_uuid=session.project_uuid,
                             lab=self.lab, project_root=session.root, origin=self.origin, dry_run=dry_run,
                             check_files=self.options.check_files, executors=executors or None)

    def _derived(self, rows: Sequence[Any], *, dry_run: bool, pending: Sequence[str] = ()):
        session = self.session
        return import_derived_samples(session.inputs_store, rows, owner=session.owner,
                                      project_uuid=session.project_uuid, dry_run=dry_run, pending_samples=pending)

    def plan(self) -> Dict[str, Any]:
        """What the import would write, and its issues (a dry run; writes nothing)."""
        self.check_owner()
        inputs, derived = self.read_inputs()
        report = self._create(inputs, dry_run=True)
        plan: Dict[str, Any] = {"inputs": report.to_dict()}
        if derived:
            pending = [row["sample_name"] for row in report.samples if row["status"] == "new"]
            plan["derived_samples"] = self._derived(derived, dry_run=True, pending=pending).to_dict()
        return plan

    # -- run ------------------------------------------------------------------

    def execute(self, run: TaskRun) -> TaskSummary:
        """Import, then summarize (the task's ``qc.json`` and ``report.html``)."""
        inputs, derived = self.read_inputs()
        failures: List[TaskIssue] = []
        report = self._create(inputs, dry_run=bool(derived))
        if derived and report.ok:
            pending = [row["sample_name"] for row in report.samples if row["status"] == "new"]
            check = self._derived(derived, dry_run=True, pending=pending)
            if check.ok:
                report = self._create(inputs, dry_run=False)
                if report.ok:
                    self.derived_report = self._derived(derived, dry_run=False)
            else:
                self.derived_report = check
        self.report = report
        issues: List[Issue] = list(report.issues) + list(self.derived_report.issues if self.derived_report else [])
        for issue in issues:
            if issue.is_error:
                failures.append(TaskIssue(issue.code, issue.line(), details=issue.to_dict()))
            else:
                self.notes.append(issue.line())
        written = report.written or bool(self.derived_report and self.derived_report.written)
        base = "failed" if failures else ("completed" if written else "cached")
        observations = self.observations(report, issues) if not failures else []
        counts = {table: int(value.get("new", 0)) for table, value in report.counts.items()
                  if isinstance(value, Mapping)}
        if self.derived_report is not None:
            counts["derived_samples"] = int(self.derived_report.counts.get("new", 0))
        metrics = {"inputs": report.to_dict()}
        if self.derived_report is not None:
            metrics["derived_samples"] = self.derived_report.to_dict()
        return summarize(run, observations=observations, failures=failures, metrics=metrics,
                         base_status=base, counts=counts)

    def observations(self, report: InputsReport, issues: Sequence[Issue]) -> List[Dict[str, Any]]:
        """Time points and untreated controls per touched reaction group; FASTQ problems."""
        from nerd.store.connect import open_store

        observations: List[Dict[str, Any]] = []
        labels = [group["label"] for group in report.reaction_groups]
        if labels and self.session.inputs_store.is_file():
            conn = open_store(self.session.inputs_store, "inputs", read_only=True,
                              project_uuid=self.session.project_uuid)
            try:
                for label in labels:
                    row = conn.execute("SELECT id FROM reaction_groups WHERE label = ?", (label,)).fetchone()
                    if row is None:
                        continue
                    group_id = str(row[0])
                    times, untreated = conn.execute(
                        "SELECT COUNT(DISTINCT CASE WHEN s.treated = 1 THEN s.reaction_time_s END), "
                        "SUM(CASE WHEN s.treated = 0 THEN 1 ELSE 0 END) FROM reaction_group_members m "
                        "JOIN samples s ON s.id = m.sample_id WHERE m.group_id = ?", (group_id,)).fetchone()
                    entity = ("reaction_group", group_id)
                    item = "reaction group %s" % label
                    observations.append(qc.observe("group_time_points", int(times or 0), item=item, entity=entity))
                    observations.append(qc.observe("group_untreated_controls", int(untreated or 0), item=item,
                                                   entity=entity))
            finally:
                conn.close()
        problems = [issue for issue in issues if issue.code in FASTQ_CODES]
        observations.append(qc.observe("fastq_missing_or_empty", len(problems),
                                       message="; ".join(issue.line() for issue in problems[:10]) or None))
        return observations


__all__ = ["CreateTask", "TASK_KEYS"]
