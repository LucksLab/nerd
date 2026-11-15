# nerd/pipeline/tasks/base.py
"""
Defines the abstract base class for tasks and the context for their execution.
"""

import abc
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass, field
from typing import Tuple, Dict, Any, Optional, List

from nerd.utils.config import output_dir_for
from nerd.utils.logging import get_logger
from nerd.utils.paths import make_run_dir, update_latest_symlink, get_command_log_path
from nerd.utils.hashing import cache_key, config_hash
from nerd import qc
from nerd.errors import SelectionError
from nerd.utils.io import tail_lines
from nerd.db import api as db_api
from nerd.pipeline.runners.local import LocalRunner
from nerd.reporting.summary import ArtifactReference, TaskIssue, TaskSummary


class NoWorkPerformedError(SelectionError):
    """A workflow finished without attempting a single item."""


class CommandFailedError(SystemExit):
    """A task's shell command exited non-zero; carries its command.log tail.

    Subclasses SystemExit (with ``code`` set to the exit code) so existing
    callers that catch SystemExit keep working.
    """

    def __init__(self, exit_code: int, message: str, log_path: Path, log_tail: str):
        super().__init__(exit_code)
        self.exit_code = exit_code
        self.message = message
        self.log_path = str(log_path)
        self.log_tail = log_tail

    def __str__(self) -> str:
        return self.message


@dataclass
class TaskContext:
    """
    Provides execution context for a task, including database connections,
    configuration, and paths.
    """
    db: sqlite3.Connection
    backend: str
    workdir: Path
    threads: int
    mem_gb: int
    time: str
    label: str
    output_dir: str
    executor_profile: Optional[str] = None


@dataclass
class TaskScopeMember:
    """
    Associates a task run with a specific domain entity (sample, rg, etc.).
    """
    kind: str
    ref_id: Optional[int] = None
    label: Optional[str] = None
    extra: Optional[Dict[str, Any]] = None


@dataclass
class TaskScope:
    """
    Describes the scope that a task execution applies to.
    """
    kind: str
    scope_id: Optional[int] = None
    label: Optional[str] = None
    members: List[TaskScopeMember] = field(default_factory=list)

    def with_member(self, member: TaskScopeMember) -> "TaskScope":
        self.members.append(member)
        return self


@dataclass
class WorkUnit:
    """One independently schedulable slice of a scientific task."""

    key: str
    label: str
    config: Dict[str, Any]
    scope_kind: Optional[str] = None
    scope_id: Optional[int] = None


@dataclass
class Selection:
    """What a run would select, reported by ``nerd run ... --dry-run``.

    ``items`` maps a kind (samples, reaction_groups, reactions, series, ...)
    to the selected names; ``details`` holds anything else worth showing,
    such as the engine or the external commands a run would execute.
    """

    workflow: str
    label: Optional[str] = None
    items: Dict[str, List[Any]] = field(default_factory=dict)
    details: Dict[str, Any] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)
    cached_task_id: Optional[int] = None
    output_dir: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": "1.0", "status": "dry_run", "workflow": self.workflow,
            "label": self.label, "output_dir": self.output_dir,
            "counts": {kind: len(values) for kind, values in self.items.items()},
            "selection": {kind: list(values) for kind, values in self.items.items()},
            "details": dict(self.details), "notes": list(self.notes),
            "cached_task_id": self.cached_task_id,
        }

    def render_human(self, limit: int = 20) -> str:
        lines = ["Dry run: %s (label %s). Nothing was written." % (self.workflow, self.label or "-")]
        if self.output_dir:
            lines.append("output_dir: %s" % self.output_dir)
        for kind, values in self.items.items():
            lines.append("%s: %d" % (kind, len(values)))
            for value in list(values)[:limit]:
                lines.append("  - %s" % (value,))
            if len(values) > limit:
                lines.append("  ... and %d more (use --json for all)" % (len(values) - limit))
        for key, value in self.details.items():
            if isinstance(value, (list, tuple)):
                lines.append("%s:" % key)
                lines.extend("  %s" % (item,) for item in value)
            else:
                lines.append("%s: %s" % (key, value))
        if self.cached_task_id is not None:
            lines.append("cache: an identical config already completed as task %s; "
                         "a real run would be skipped (set force_run: true to rerun)."
                         % self.cached_task_id)
        lines.extend("note: %s" % note for note in self.notes)
        return "\n".join(lines) + "\n"


def status_message(summary: TaskSummary) -> Optional[str]:
    """Short task-row message describing why a run is not plainly completed."""
    if summary.status == "completed":
        return None
    flagged = [check for check in summary.checks if check.status in {"warn", "fail"}]
    parts = []
    if summary.counts.get("failed"):
        parts.append("%s of %s items failed" % (summary.counts.get("failed"), summary.counts.get("attempted")))
    if flagged:
        parts.append("QC flagged %d check(s): %s" % (
            len(flagged), ", ".join(sorted({check.name for check in flagged}))))
    return "; ".join(parts) or None


class Task(abc.ABC):
    """
    An abstract base class for a runnable task in the pipeline.
    """
    name: str = "base_task"
    scope_kind: str = "sample"  # Default scope; tasks may override resolve_scope()
    #: Thresholds for this run, set from the config before outputs are consumed.
    qc_thresholds: Dict[str, Dict[str, float]] = {}

    def qc_param(self, check: str, key: str) -> Optional[float]:
        """A check parameter such as ``floor`` from the configured thresholds."""
        value = (getattr(self, "qc_thresholds", {}) or {}).get(check, {}).get(key)
        return float(value) if value is not None else None

    def plan_work_units(
        self,
        ctx: TaskContext,
        cfg: Dict[str, Any],
        inputs: Any,
        params: Any,
    ) -> List[WorkUnit]:
        """Return independently schedulable units; workflows are single-unit by default."""
        return [WorkUnit("main", self.name, cfg)]

    def validate_block(self, cfg: Dict[str, Any]) -> None:
        """Check this workflow's block against its spec (public workflows only)."""
        from nerd.specs import WORKFLOW_SPECS, block_errors
        from nerd.errors import ConfigError

        if self.name not in WORKFLOW_SPECS:
            return
        problems = block_errors(self.name, cfg.get(self.name))
        if problems:
            raise ConfigError(problems[0] if len(problems) == 1 else
                              "%d problems:\n- %s" % (len(problems), "\n- ".join(problems)))

    def plan(self, ctx: TaskContext, inputs: Any, params: Any) -> Selection:
        """What this run would select; must not write to the database or disk.

        Called by ``exec(dry_run=True)`` after prepare() and input_fingerprint(),
        before any task row or run directory exists. Workflows override this
        with their read-only selectors.
        """
        return Selection(workflow=self.name)

    def exec(self, db_conn: sqlite3.Connection, cfg: Dict[str, Any], verbose: bool = False,
             dry_run: bool = False):
        """
        Orchestrates the full lifecycle of a task execution.

        With ``dry_run`` it stops after preparing inputs and returns a
        :class:`Selection` (see :meth:`plan`) without writing anything.
        """
        self.validate_block(cfg)
        log = get_logger(__name__)
        total_started = time.monotonic()
        started_at = datetime.now().isoformat()
        output_dir = str(output_dir_for(cfg))
        label = cfg.get("run", {}).get("label")
        if not label:
            raise ValueError("Configuration must contain a 'run.label'.")
        
        label_path = Path(output_dir) / label  # Updated to use output_dir from config

        # 0. Validate QC thresholds and prepare inputs. Preparation runs before
        # the cache lookup because the cache key includes a fingerprint of the
        # input rows that prepare() selects.
        cfg_hash_short = config_hash(cfg, length=7)
        self.qc_thresholds = qc.thresholds_for(cfg, self.name)
        task_block = cfg.get(self.name)
        force_rerun = False
        if isinstance(task_block, dict):
            force_rerun = bool(task_block.get("force_run")) or bool(task_block.get("overwrite"))
        prepare_started = time.monotonic()
        inputs, params = self.prepare(cfg)
        fingerprint = self.input_fingerprint(db_conn, inputs)
        cache_key_full = cache_key(cfg, fingerprint, length=64)

        # 0.5. Check for an existing completed task with same signature and skip if found
        # Robustly detect prior completion even if a newer 'cached' entry exists
        existing = db_api.find_completed_task_by_signature(db_conn, label, output_dir, cache_key_full)
        if dry_run:
            selection = self.plan(self._plan_context(db_conn, cfg, label, output_dir), inputs, params)
            selection.workflow = self.name
            selection.label = label
            selection.output_dir = str(label_path)
            if existing is not None and not force_rerun:
                selection.cached_task_id = int(existing["id"])
            return selection
        cached_scope = self.resolve_scope(ctx=None, inputs=None)
        if existing is not None and not force_rerun:
            # Record a cached task to make the skip visible in DB, then return
            msg = f"Identical config (cfg={cfg_hash_short}) and inputs previously completed as task_id={existing['id']} — skipping."
            cached_task_id = db_api.record_cached_task(
                db_conn, self.name, cached_scope.kind, cached_scope.scope_id, cfg.get("run", {}).get("backend", "local"),
                output_dir, label, cache_key_full, msg,
                tool=self.task_tool(inputs=None), tool_version=self.task_tool_version(inputs=None)
            )
            log.info("%s", msg)
            ended_at = datetime.now().isoformat()
            return TaskSummary(
                status="cached", workflow=self.name, task_id=cached_task_id,
                source_task_id=int(existing["id"]), label=label,
                plugin=self.task_tool(inputs=None), version=self.task_tool_version(inputs=None),
                started_at=started_at, ended_at=ended_at,
                duration_seconds=round(time.monotonic() - total_started, 6),
                timings={"preparation_seconds": 0.0, "execution_seconds": 0.0,
                         "collection_seconds": 0.0},
                counts={"attempted": 0, "succeeded": 0, "failed": 0, "skipped": 1},
                metrics={"source_status": existing["state"]},
                warnings=[TaskIssue(
                    "cached",
                    "Nothing was run: an identical config already completed as task %s "
                    "(status %s) with the same inputs, and its results and QC reflect the "
                    "database as it was then. Set force_run: true in the %s block to run again."
                    % (existing["id"], existing["state"], self.name),
                )],
                database_path=self._database_path(db_conn),
                next_actions=["nerd task show %s" % existing["id"]],
            )

        # 1. Create a unique directory for this run.
        run_dir = make_run_dir(label_path, self.name, suffix=f"__cfg-{cfg_hash_short}")

        # The logger is already configured by the CLI, but we could add a file handler here.
        log.info("Executing task '%s' in run directory: %s", self.name, run_dir)

        # 2. Create the task context.
        run_cfg = cfg.get("run", {})
        # Prefer new slurm_config for resource keys (cpus, memory, time) if present
        remote_block = (run_cfg.get("remote") or {})
        slurm_config = (remote_block.get("slurm_config") or run_cfg.get("slurm_config") or {})

        def _pick_mem(val_run, val_slurm):
            v = val_run if val_run not in (None, "") else val_slurm
            if v in (None, ""):
                return 32
            try:
                return int(v)
            except Exception:
                # If string like '32G' was provided, strip suffix safely
                try:
                    return int(str(v).rstrip().rstrip('GgMm'))
                except Exception:
                    return 32

        threads_val = run_cfg.get("threads")
        mem_val = run_cfg.get("mem_gb")
        time_val = run_cfg.get("time")

        ctx = TaskContext(
            db=db_conn,
            backend=run_cfg.get("backend", "local"),
            workdir=run_dir,
            threads=int(threads_val if threads_val not in (None, "") else slurm_config.get("cpus", 8)),
            mem_gb=_pick_mem(mem_val, slurm_config.get("memory")),
            time=str(time_val if time_val not in (None, "") else slurm_config.get("time", "02:00:00")),
            label=label,
            output_dir=output_dir  # Added output_dir to context
        )

        # 3. Prepare execution (inputs were prepared before the cache lookup).
        execution_provenance = None
        if hasattr(self, "prepare_execution"):
            from nerd.scheduler.profiles import load_executor_profile

            execution_profile = load_executor_profile(cfg)
            if hasattr(self, "validate_execution_config"):
                self.validate_execution_config(inputs, execution_profile)
            if execution_profile.executor_type != "local":
                raise RuntimeError(
                    "Containerized Slurm tasks must be launched with 'nerd submit'."
                )
            execution_provenance = self.prepare_execution(cfg, execution_profile, ctx, inputs)
        scope = self.resolve_scope(ctx, inputs)
        preparation_seconds = time.monotonic() - prepare_started
        
        # 4. Record the start of the task in the database.
        task_id = db_api.begin_task(
            ctx.db, self.name, scope.kind, scope.scope_id,
            ctx.backend, ctx.output_dir, ctx.label, cache_key=cache_key_full,
            tool=self.task_tool(inputs), tool_version=self.task_tool_version(inputs)
        )
        if task_id is None:
            log.error("Failed to begin task in database. Aborting.")
            raise SystemExit(1)
        if scope.members:
            try:
                db_api.record_task_scope_members(ctx.db, task_id, scope.members)
            except Exception:
                log.exception("Failed to record task scope members for task_id=%s", task_id)

        # 5. Build the command to be executed.
        cmd = self.command(ctx, inputs, params)
        if execution_provenance is not None:
            from nerd.containers import write_provenance
            from nerd.scheduler import store as scheduler_store

            execution_provenance["command"] = cmd
            write_provenance(run_dir / ".nerd-container-provenance.json", execution_provenance)
            scheduler_store.record_container_provenance(ctx.db, task_id, execution_provenance)
        rc = 0
        execution_started = time.monotonic()

        # 6. Run the command using the appropriate runner.
        if cmd:
            backend = str(ctx.backend).lower()
            log.info("Starting command (backend=%s) in %s", backend or "local", run_dir)
            log.debug("Executing command: %s", cmd)
            if backend in {"slurm", "remote_slurm"}:
                db_api.finish_task(
                    ctx.db,
                    task_id,
                    "failed",
                    "Blocking Slurm execution is no longer supported; use 'nerd submit'.",
                )
                raise RuntimeError(
                    "Slurm tasks must be launched with 'nerd submit' so their job ID and "
                    "attempt state survive controller disconnection."
                )
            # Select runner based on backend
            if backend in {"slurm", "remote_slurm", "ssh", "login", "remote_login", "remote"}:
                try:
                    from nerd.pipeline.runners.remote import RemoteRunner
                    mode = "slurm" if backend in {"slurm", "remote_slurm"} else "ssh"
                    runner = RemoteRunner(mode=mode)
                except Exception:
                    log.exception("Failed to load RemoteRunner; falling back to LocalRunner.")
                    runner = LocalRunner()
            else:
                runner = LocalRunner()

            # Build optional environment for runner
            env = dict(run_cfg.get("env", {}) or {})
            if backend in {"slurm", "remote_slurm", "ssh", "login", "remote_login", "remote"}:
                # Allow settings under 'remote' (recommended), fallback to legacy 'slurm' or 'ssh'
                remote_cfg = (run_cfg.get("remote") or {})
                slurm_cfg = (run_cfg.get("slurm") or run_cfg.get("ssh") or remote_cfg)
                slurm_conf = (slurm_cfg.get("slurm_config") or run_cfg.get("slurm_config") or {})
                # SSH settings
                ssh_cfg = slurm_cfg.get("ssh") or {}
                if ssh_cfg.get("host"):
                    env["SLURM_REMOTE_HOST"] = str(ssh_cfg.get("host"))
                if ssh_cfg.get("user"):
                    env["SLURM_REMOTE_USER"] = str(ssh_cfg.get("user"))
                if ssh_cfg.get("port"):
                    env["SLURM_SSH_PORT"] = str(ssh_cfg.get("port"))
                if ssh_cfg.get("options"):
                    env["SLURM_SSH_OPTIONS"] = str(ssh_cfg.get("options"))
                # Remote base dir for staging
                if slurm_cfg.get("remote_base_dir"):
                    env["SLURM_REMOTE_BASE_DIR"] = str(slurm_cfg.get("remote_base_dir"))
                if backend in {"slurm", "remote_slurm"}:
                    # sbatch resources
                    part = slurm_conf.get("partition") or slurm_cfg.get("partition")
                    acct = slurm_conf.get("account") or slurm_cfg.get("account")
                    time_s = slurm_conf.get("time") or slurm_cfg.get("time") or ctx.time
                    cpus = slurm_conf.get("cpus")
                    mem = slurm_conf.get("memory")
                    if part:
                        env["SLURM_PARTITION"] = str(part)
                    if acct:
                        env["SLURM_ACCOUNT"] = str(acct)
                    env["SLURM_TIME"] = str(time_s)
                    if cpus not in (None, ""):
                        env["SLURM_CPUS"] = str(cpus)
                    if mem not in (None, ""):
                        m = str(mem)
                        # If plain number, assume GB and add 'G'
                        if m.isdigit():
                            m = f"{m}G"
                        env["SLURM_MEM"] = m
                # Optional preamble and stage-out patterns
                preamble = slurm_cfg.get("preamble")
                if isinstance(preamble, list):
                    env["SLURM_PREAMBLE"] = "\n".join(str(x) for x in preamble)
                elif isinstance(preamble, str):
                    env["SLURM_PREAMBLE"] = preamble
                patterns = slurm_cfg.get("stage_out")
                combined: List[str] = []
                if isinstance(patterns, list):
                    combined.extend(str(x) for x in patterns)
                elif isinstance(patterns, str):
                    combined.extend([p.strip() for p in patterns.split(',') if p.strip()])
                extra = self.stage_out_patterns() or []
                if extra:
                    combined.extend(extra)
                if combined:
                    env["SLURM_STAGE_OUT"] = ",".join(combined)

            # Task-provided stage-in specification (e.g., local files to upload to remote)
            try:
                import json as _json
                if hasattr(self, "stage_in_pairs"):
                    pairs = self.stage_in_pairs()  # list of dicts {src, dst}
                    if pairs:
                        env["SLURM_STAGE_IN"] = _json.dumps(pairs)
            except Exception:
                pass

            rc = runner.run(cmd, run_dir, env=env or None)

            # Record the attempt.
            db_api.attempt(ctx.db, task_id, 1, cmd, {}, get_command_log_path(run_dir))
        execution_seconds = time.monotonic() - execution_started
        
        # 7. Check the result and update the task status.
        if rc != 0:
            command_log = get_command_log_path(run_dir)
            log_tail = tail_lines(command_log, 20)
            message = "Command returned non-zero exit code: %d. Last lines of %s:\n%s" % (
                rc, command_log, log_tail or "(command.log is empty)"
            )
            # The CLI logs the raised error (message includes the tail) to stderr.
            log.error("Task command failed with exit code %d (log: %s).", rc, command_log)
            db_api.finish_task(ctx.db, task_id, "failed", message)
            raise CommandFailedError(rc, message, command_log, log_tail)

        # 8. Consume the outputs of the task.
        log.info("Command completed successfully. Consuming outputs.")
        try:
            collection_started = time.monotonic()
            result = self.consume_outputs(ctx, inputs, params, run_dir, task_id=task_id)
            self.ensure_work_performed(result)
            collection_seconds = time.monotonic() - collection_started
        except Exception as exc:
            db_api.finish_task(
                ctx.db,
                task_id,
                "failed",
                "Output validation failed: %s" % exc,
            )
            log.exception("Output validation failed for task_id=%s: %s", task_id, exc)
            raise

        # 9. Evaluate counts and QC, write qc.json/report.html, record the status.
        ended_at = datetime.now().isoformat()
        summary = self.finalize_run(
            ctx, inputs, params, result, task_id=task_id, run_dir=run_dir,
            started_at=started_at, ended_at=ended_at,
            timings={
                "preparation_seconds": round(preparation_seconds, 6),
                "execution_seconds": round(execution_seconds, 6),
                "collection_seconds": round(collection_seconds, 6),
            },
            duration_seconds=round(time.monotonic() - total_started, 6),
        )
        db_api.finish_task(ctx.db, task_id, summary.status, status_message(summary))
        log.info("Task '%s' (ID: %d) finished with status %s.", self.name, task_id, summary.status)

        # 10. Update the 'latest' symlink to point to this run.
        if summary.status != "failed":
            update_latest_symlink(label_path, self.name, run_dir)
        return summary

    @staticmethod
    def _plan_context(db_conn: sqlite3.Connection, cfg: Dict[str, Any], label: str,
                      output_dir: str) -> TaskContext:
        """A TaskContext for plan(): no run directory exists, so workdir is a placeholder."""
        run_cfg = cfg.get("run", {}) or {}
        return TaskContext(
            db=db_conn, backend=run_cfg.get("backend", "local"),
            workdir=Path("<run-dir>"), threads=int(run_cfg.get("threads") or 1),
            mem_gb=0, time=str(run_cfg.get("time") or ""), label=label, output_dir=output_dir,
            executor_profile=run_cfg.get("executor"),
        )

    def input_fingerprint(self, db: sqlite3.Connection, inputs: Any) -> Optional[str]:
        """Hash of the input rows this run will read, or None when it reads none.

        The cache key is hash(config + fingerprint), so an identical config is
        rerun when the rows it selects have changed. Called after prepare()
        and before the cache lookup; it must not write to the database.
        """
        return None

    def finalize_run(
        self, ctx: TaskContext, inputs: Any, params: Any, result: Any, *,
        task_id: int, run_dir: Path, started_at: Optional[str] = None,
        ended_at: Optional[str] = None,
        timings: Optional[Dict[str, Optional[float]]] = None,
        duration_seconds: Optional[float] = None,
    ) -> TaskSummary:
        """Build the summary with QC applied and write the per-run QC files.

        Shared by the synchronous path and scheduler collection so both
        report the same status for the same outputs.
        """
        details = dict(result) if isinstance(result, dict) else {}
        observations = list(details.get("checks") or [])
        summary = self.build_summary(
            ctx, inputs, params, result, task_id=task_id, run_dir=run_dir,
            status="completed", started_at=started_at, ended_at=ended_at,
            timings=timings, duration_seconds=duration_seconds,
        )
        try:
            qc_path, report_path = qc.write_run_files(
                ctx.db, summary, run_dir,
                thresholds=getattr(self, "qc_thresholds", {}) or {},
                observations=observations,
                distributions=details.get("distributions"),
                entities=details.get("entities"),
                plots=details.get("plots"),
            )
        except OSError as exc:
            get_logger(__name__).warning("Could not write QC files to %s: %s", run_dir, exc)
        else:
            summary.artifacts.append(ArtifactReference("qc_json", str(qc_path), exists=True))
            summary.artifacts.append(ArtifactReference("report_html", str(report_path), exists=True))
        return summary

    def ensure_work_performed(self, result: Any) -> None:
        """Fail a run whose own counts report that nothing was attempted.

        A workflow that selects zero items (an empty database, or filters that
        exclude every row) has not produced a result. Recording it as
        completed would also make the identical config a cache hit later, so
        the empty outcome would be reused after the inputs are fixed. Results
        that carry no ``attempted`` count are left alone.
        """
        counts = result.get("counts") if isinstance(result, dict) else None
        if not isinstance(counts, dict) or "attempted" not in counts:
            return
        if int(counts["attempted"] or 0) == 0:
            raise NoWorkPerformedError(
                "No work was performed: %s selected 0 items. Check the selection "
                "and filters in the config, and that the upstream step has "
                "written its results to this database." % self.name
            )

    @staticmethod
    def _database_path(conn: sqlite3.Connection) -> Optional[str]:
        try:
            return str(Path(conn.execute("PRAGMA database_list").fetchone()[2]).resolve())
        except Exception:
            return None

    def build_summary(
        self, ctx: TaskContext, inputs: Any, params: Any, result: Any, *,
        task_id: int, run_dir: Path, status: str, started_at: Optional[str] = None,
        ended_at: Optional[str] = None,
        timings: Optional[Dict[str, Optional[float]]] = None,
        duration_seconds: Optional[float] = None,
    ) -> TaskSummary:
        """Build an evidence-backed summary from a task's optional result mapping."""
        details = dict(result) if isinstance(result, dict) else {}
        for key in ("distributions", "entities", "plots"):
            details.pop(key, None)
        checks = qc.evaluate(
            self.name, list(details.pop("checks", []) or []),
            getattr(self, "qc_thresholds", {}) or {},
        )
        counts = dict(details.pop("counts", {}) or {})
        counts.setdefault("attempted", 1)
        counts.setdefault("succeeded", 1 if status == "completed" else 0)
        counts.setdefault("failed", 0)
        counts.setdefault("skipped", 0)
        if status == "completed" and counts.get("failed", 0) > 0:
            status = "partial_success" if counts.get("succeeded", 0) > 0 else "failed"
        command_log = get_command_log_path(run_dir)
        artifacts = [
            ArtifactReference("output_directory", str(run_dir), exists=run_dir.exists()),
            ArtifactReference("command_log", str(command_log), exists=command_log.exists()),
        ]
        for item in details.pop("artifacts", []) or []:
            artifacts.append(item if isinstance(item, ArtifactReference) else ArtifactReference(**item))
        plugin = details.pop("plugin", None) or self.task_tool(inputs)
        engine = details.pop("engine", None)
        version = details.pop("version", None) or self.task_tool_version(inputs)
        status = qc.combine_status(status, checks)
        return TaskSummary(
            status=status, workflow=self.name, task_id=task_id, label=ctx.label,
            plugin=plugin, engine=engine, version=version,
            started_at=started_at, ended_at=ended_at,
            duration_seconds=duration_seconds, timings=timings or {}, counts=counts,
            metrics=dict(details.pop("metrics", {}) or {}),
            warnings=list(details.pop("warnings", []) or []),
            failures=list(details.pop("failures", []) or []), checks=checks,
            artifacts=artifacts,
            log_path=str(command_log),
            database_path=self._database_path(ctx.db),
            next_actions=["nerd task show %s" % task_id],
        )

    def scope_id(self, ctx: Optional[TaskContext], inputs: Any) -> Optional[int]:
        """Determines the primary ID for the task's scope (e.g., a sample ID)."""
        return None

    def resolve_scope(self, ctx: Optional[TaskContext], inputs: Any) -> TaskScope:
        """
        Compute the scope metadata for this task execution. Default implementation
        uses the class-level scope_kind and scope_id() result.
        """
        scope_kind = getattr(self, "scope_kind", "global") or "global"
        try:
            scope_value = self.scope_id(ctx, inputs)
        except Exception:
            scope_value = None
        return TaskScope(kind=scope_kind, scope_id=scope_value)

    def task_tool(self, inputs: Any) -> Optional[str]:
        return None

    def task_tool_version(self, inputs: Any) -> Optional[str]:
        return None

    @abc.abstractmethod
    def prepare(self, cfg: Dict[str, Any]) -> Tuple[Any, Any]:
        """
        Prepare inputs and parameters for the task from the configuration.
        
        Returns:
            A tuple of (inputs, params).
        """
        raise NotImplementedError

    @abc.abstractmethod
    def command(self, ctx: TaskContext, inputs: Any, params: Any) -> Optional[str]:
        """
        Construct the shell command to be executed.
        
        Returns:
            A string command, or None if no command is needed.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def consume_outputs(self, ctx: TaskContext, inputs: Any, params: Any, run_dir: Path, task_id: Optional[int] = None):
        """
        Process the outputs after the command has successfully run.
        """
        raise NotImplementedError

    def stage_out_patterns(self) -> Optional[List[str]]:
        """Optional additional stage-out patterns a task wants the runner to fetch."""
        return None
