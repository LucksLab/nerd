"""Project-aware analysis configuration validation, resolution, and templates."""

from __future__ import annotations

from copy import deepcopy
from difflib import get_close_matches
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

import yaml

from nerd import specs as _specs
from nerd.errors import ConfigError
from nerd.project import ProjectConfig, ProjectContext
from nerd.scheduler.profiles import load_executor_profile
from nerd.utils.config import (
    LoadedConfig, load_config, missing_path_message, output_dir_for, resolved_paths,
)


WORKFLOWS = set(_specs.WORKFLOWS)
ROOT_SECTIONS = set(_specs.ROOT_SECTIONS)
RUN_KEYS = set(_specs.RunOptions.model_fields)
SECRET_MARKERS = (
    "password", "passphrase", "private_key", "secret", "token", "api_key",
    "access_key", "identity_file", "key_file",
)


class ConfigValidationError(ConfigError):
    """An actionable analysis configuration error."""


_suggest = _specs.suggest


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> Dict[str, Any]:
    result = deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def resolve_config(
    path: Path, *, context: Optional[ProjectContext] = None,
    executor: Optional[str] = None,
) -> Tuple[LoadedConfig, Optional[ProjectConfig]]:
    """Merge project defaults -> source-relative YAML -> explicit executor."""
    # T6: `nerd run create SHEET.csv` passes a config built in memory.
    source = path if isinstance(path, LoadedConfig) else load_config(path)
    forbidden = set(source) & {"project", "project_id", "project_name"}
    if forbidden:
        raise ConfigValidationError(
            "Analysis YAML must not redefine project identity (%s); set the canonical "
            "name only in .nerd/project.toml." % ", ".join(sorted(forbidden))
        )
    project = (context or ProjectContext()).resolve_project(config_path=source.source_path)
    merged: Dict[str, Any] = dict(source)
    inherited: Dict[str, Any] = {}
    defaults_used: Dict[str, Dict[str, Any]] = {}
    if project is not None:
        inherited = project.analysis_defaults()
        # [defaults.<workflow>] (lab, then project) applies only to the
        # workflow this YAML selects; adding other workflow sections would
        # make the config select several.
        for workflow, block in (getattr(project, "defaults", None) or {}).items():
            if workflow in source and isinstance(source.get(workflow) or {}, dict):
                defaults_used[workflow] = block
                inherited[workflow] = deepcopy(block)
                if source.get(workflow) is None:
                    merged[workflow] = {}
        merged = _deep_merge(inherited, merged)
    if executor:
        run_block = merged.setdefault("run", {})
        if not isinstance(run_block, dict):
            raise ConfigValidationError("run must be a mapping.")
        run_block["executor"] = executor
    resolved = LoadedConfig(merged, source.source_path)
    # Scientific cache identity uses authored YAML plus effective executor/tool
    # settings, not project name/root/database metadata.
    resolved.hash_data = deepcopy(source.hash_data)
    resolved.authored = deepcopy(source.hash_data)
    if defaults_used:
        # Defaults change what runs, so they are part of the cache identity,
        # as written (not as resolved on this computer).
        from nerd.settings.defaults import merge, written

        for workflow, block in defaults_used.items():
            resolved.hash_data[workflow] = merge(
                written(block), resolved.hash_data.get(workflow) or {})
    if project is not None:
        effective_run = merged.get("run", {}) or {}
        effective_profiles = merged.get("executors", {}) or {}
        if not isinstance(effective_run, dict):
            effective_run = {}
        if not isinstance(effective_profiles, dict):
            effective_profiles = {}
        if effective_run.get("executor"):
            resolved.hash_data.setdefault("run", {})["executor"] = effective_run["executor"]
        selected = effective_run.get("executor") or effective_run.get("executor_profile")
        if selected and selected in effective_profiles:
            hash_profiles = resolved.hash_data.setdefault("executors", {})
            if isinstance(hash_profiles, dict):
                hash_profiles[selected] = deepcopy(effective_profiles[selected])
        if project.containers:
            resolved.hash_data["containers"] = deepcopy(project.containers)
    if executor:
        hash_run = resolved.hash_data.setdefault("run", {})
        if isinstance(hash_run, dict):
            hash_run["executor"] = executor
    _strip_qc(resolved.hash_data)
    resolved.project = project
    resolved.inherited = inherited
    return resolved, project


def _strip_qc(hash_data: Any) -> None:
    """QC thresholds judge results; they do not change them, so they are not
    part of the scientific cache identity."""
    if not isinstance(hash_data, dict):
        return
    hash_data.pop("qc", None)
    for workflow in WORKFLOWS:
        block = hash_data.get(workflow)
        if isinstance(block, dict):
            block.pop("qc", None)


def selected_workflow(cfg: Mapping[str, Any], requested: Optional[str] = None) -> str:
    present = [name for name in WORKFLOWS if name in cfg]
    if requested:
        if requested not in WORKFLOWS:
            raise ConfigValidationError(
                "Unknown workflow %r.%s" % (requested, _suggest(requested, WORKFLOWS))
            )
        if requested not in cfg:
            raise ConfigValidationError("Configuration must contain a %r section." % requested)
        return requested
    if len(present) != 1:
        raise ConfigValidationError(
            "Configuration must select exactly one workflow section; found %s. "
            "Choose one of: %s." % (len(present), ", ".join(sorted(WORKFLOWS)))
        )
    return present[0]


def _check_known_sections(cfg: Mapping[str, Any]) -> None:
    for key in cfg:
        if key not in ROOT_SECTIONS:
            raise ConfigValidationError(
                "Unknown top-level configuration section %r.%s" % (key, _suggest(str(key), ROOT_SECTIONS))
            )
    run = cfg.get("run") or {}
    if not isinstance(run, dict):
        raise ConfigValidationError("run must be a mapping.")
    problems = [
        line for line in _specs.model_errors(_specs.RunOptions, run, "run")
        if not line.startswith("run.label")
    ]
    if problems:
        raise ConfigValidationError(_join(problems))
    executors = cfg.get("executors") or {}
    if not isinstance(executors, dict):
        raise ConfigValidationError("executors must be a mapping of named profiles.")


def _join(problems: Iterable[str]) -> str:
    problems = list(problems)
    if len(problems) == 1:
        return problems[0]
    return "%d problems:\n- %s" % (len(problems), "\n- ".join(problems))


def validate_block(workflow: str, block: Any) -> None:
    """Raise ConfigValidationError listing every problem in one workflow block."""
    problems = _specs.block_errors(workflow, block)
    if problems:
        raise ConfigValidationError(_join(problems))


def validate_config(
    cfg: Mapping[str, Any], *, workflow: Optional[str] = None,
    check_inputs: bool = True,
) -> str:
    """Validate non-mutating structure, workflow, executor, and direct inputs."""
    if not isinstance(cfg, Mapping):
        raise ConfigValidationError("Configuration root must be a mapping.")
    _check_known_sections(cfg)
    chosen = selected_workflow(cfg, workflow)
    run = cfg.get("run") or {}
    if not run.get("label"):
        raise ConfigValidationError(
            "run.label is required and is a per-run label (for example, baseline-import); "
            "it does not need to repeat the project identifier."
        )
    block = cfg.get(chosen)
    if not isinstance(block, dict):
        raise ConfigValidationError("%s must be a mapping." % chosen)
    validate_block(chosen, block)
    try:
        from nerd.qc import thresholds_for
        thresholds_for(cfg, chosen)
    except ValueError as exc:
        raise ConfigValidationError(str(exc)) from exc
    profiles = cfg.get("executors") or run.get("executors") or {}
    for name in profiles:
        try:
            # Only the selected profile (below) needs {user}; the others may
            # never run on this computer.
            load_executor_profile(dict(cfg), str(name), fill_user=False)
        except ValueError as exc:
            raise ConfigValidationError(str(exc)) from exc
    try:
        load_executor_profile(dict(cfg))
    except ValueError as exc:
        raise ConfigValidationError(str(exc)) from exc
    if check_inputs:
        _validate_input_paths(cfg, chosen)
    return chosen


def _validate_input_paths(cfg: Mapping[str, Any], workflow: str) -> None:
    """Check that every input file a config names exists (outputs are skipped)."""
    block = cfg.get(workflow) or {}
    for location, path in resolved_paths(block, workflow).items():
        key = location.rsplit(".", 1)[-1].split("[", 1)[0]
        if key in _OUTPUT_PATH_KEYS:
            continue
        if not Path(path).exists():
            raise ConfigValidationError(
                "Input %s: %s" % (location, missing_path_message(path, "path"))
            )
    # --- T6: load every sheet the config names and check its rows and
    # references, not only that the file exists (raises ConfigValidationError).
    from nerd.samples import check_config_sheets
    check_config_sheets(cfg, workflow)


# Keys that name something nerd creates or a label, not an input to check.
_OUTPUT_PATH_KEYS = {"output_dir", "cache_dir", "kinetic_data_dir", "mnova_analysis_dir", "raw_fid_dir"}


def redact(value: Any, key: str = "") -> Any:
    if any(marker in key.lower() for marker in SECRET_MARKERS):
        return "<redacted>"
    if isinstance(value, dict):
        return {str(k): redact(v, str(k)) for k, v in value.items()}
    if isinstance(value, list):
        return [redact(item) for item in value]
    return value


def resolved_view(
    cfg: LoadedConfig, project: Optional[ProjectConfig], workflow: str,
) -> Dict[str, Any]:
    run = cfg.get("run") or {}
    block = cfg.get(workflow) or {}
    profile = load_executor_profile(cfg)
    plugin = block.get("plugin")
    engine = block.get("engine")
    values: Dict[str, Any] = {
        "schema_version": "1.0",
        "project": {
            "id": project.name if project else None,
            "root": str(project.root) if project else None,
        },
        "database": str(project.database) if project else None,
        "output_directory": str(output_dir_for(cfg)),
        "config_base": str(cfg.base_dir),
        "config_file": str(cfg.source_path),
        "workflow": workflow,
        "task_label": run.get("label"),
        "executor": {"name": profile.name, "type": profile.executor_type},
        "plugin": plugin,
        "engine": engine,
        "resolved_input_paths": _collect_paths(cfg, workflow),
        "configured": redact(getattr(cfg, "authored", cfg.hash_data)),
        "inherited_defaults": redact(getattr(cfg, "inherited", {})),
    }
    return redact(values)


def _collect_paths(cfg: Mapping[str, Any], workflow: str) -> Dict[str, str]:
    """Every resolved path: YAML keys, NMR trace paths, and sheet path columns.

    Uses the same resolver as the workflows (``nerd.utils.config``), so what
    this prints is what a run would use.
    """
    found: Dict[str, str] = {
        location: str(path) for location, path in resolved_paths(dict(cfg)).items()
    }
    if workflow == "create":
        from nerd.pipeline.tasks.create import CreateTask

        block = cfg.get("create") or {}
        sections = {
            "constructs": "construct", "buffers": "buffer",
            "sequencing_runs": "sequencing_run", "samples": "samples",
            "derived_samples": "derived_samples",
        }
        for key, section in sections.items():
            sheet = block.get(key)
            if not isinstance(sheet, str) or not Path(sheet).is_file():
                continue
            rows = CreateTask()._load_sheet_rows(section, sheet, getattr(cfg, "source_path", None))
            for index, row in enumerate(rows, start=2):
                for column in ("fq_dir", "nt_info"):
                    value = row.get(column)
                    if hasattr(value, "written"):
                        found["create.%s[%s row %d].%s" % (key, Path(sheet).name, index, column)] = str(value)
    return found


def template_text(workflow: str, *, samples_file: str = "samples.csv") -> str:
    """The commented starter YAML for a workflow, rendered from its spec."""
    if workflow not in WORKFLOWS:
        raise ConfigValidationError("Unknown workflow %r.%s" % (workflow, _suggest(workflow, WORKFLOWS)))
    from nerd.specs.render import render_template

    return render_template(workflow, samples_file=samples_file)


def template_for(workflow: str, *, samples_file: str = "samples.csv") -> Dict[str, Any]:
    """The starter config as a mapping (the parsed :func:`template_text`)."""
    return yaml.safe_load(template_text(workflow, samples_file=samples_file))


def write_template(workflow: str, output: Path) -> Tuple[Path, Optional[Path]]:
    output = output.expanduser().resolve()
    if output.exists():
        raise ConfigValidationError("Refusing to overwrite existing config: %s" % output)
    output.parent.mkdir(parents=True, exist_ok=True)
    companion: Optional[Path] = None
    samples_name = "%s-samples.csv" % output.stem
    output.write_text(template_text(workflow, samples_file=samples_name), encoding="utf-8")
    if workflow == "create":
        companion = output.with_name(samples_name)
        if companion.exists():
            output.unlink()
            raise ConfigValidationError("Refusing to overwrite existing sample sheet: %s" % companion)
        companion.write_text(
            "sample_name,fq_source,fq_dir,r1_file,r2_file,reaction_group,temperature,replicate,"
            "reaction_time,probe,probe_concentration,rt_protocol,treated,buffer,construct,done_by\n",
            encoding="utf-8",
        )
    return output, companion
