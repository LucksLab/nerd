# nerd/pipeline/tasks/create.py
"""
Task for creating and ingesting initial data from a YAML configuration file.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from .base import Selection, Task, TaskContext
from nerd.utils.logging import get_logger
from nerd.db import api as db_api
from nerd.utils.config import describe_path, require_dir, require_file, resolve_relative
from nerd.fastq_sources import (
    LOCAL, SRA, check_remote_fastqs, local_fastq_paths, normalize_source,
    profile_for_source,
)

log = get_logger(__name__)

class CreateTask(Task):
    """
    A task for initial data ingestion from a structured YAML file.
    This task reads construct, buffer, sequencing run, and sample information
    and populates the corresponding tables in the database.
    """
    name = "create"
    scope_kind = "global"  # This task operates at a global level, not on a specific sample/rg

    _HEADER_MAPS: Dict[str, Dict[str, str]] = {
        "construct": {
            "family": "family",
            "name": "name",
            "version": "version",
            "sequence": "sequence",
            "disp_name": "disp_name",
            "display_name": "disp_name",
            "nt_info": "nt_info",
            "nt_info_csv": "nt_info",
            "nt_info_path": "nt_info",
        },
        "buffer": {
            "name": "name",
            "buffer_name": "name",
            "ph": "pH",
            "p_h": "pH",
            "pH": "pH",
            "composition": "composition",
            "disp_name": "disp_name",
            "display_name": "disp_name",
        },
        "sequencing_run": {
            "run_name": "run_name",
            "name": "run_name",
            "date": "date",
            "sequencer": "sequencer",
            "run_manager": "run_manager",
            "operator": "run_manager",
        },
        "samples": {
            "sample_name": "sample_name",
            "fq_source": "fq_source",
            "fastq_source": "fq_source",
            "fq_dir": "fq_dir",
            "fastq_dir": "fq_dir",
            "r1": "r1_file",
            "r1_file": "r1_file",
            "r2": "r2_file",
            "r2_file": "r2_file",
            "reaction_group": "reaction_group",
            "rxn_group": "reaction_group",
            "temperature": "temperature",
            "replicate": "replicate",
            "reaction_time": "reaction_time",
            "probe": "probe",
            "probe_concentration": "probe_concentration",
            "probe_conc": "probe_concentration",
            "rt": "rt_protocol",
            "RT": "rt_protocol",
            "rt_protocol": "rt_protocol",
            "done_by": "done_by",
            "treated": "treated",
            "buffer": "buffer",
            "buffer_disp": "buffer",
            "construct": "construct",
            "construct_disp": "construct",
            "sequencing_run_name": "sequencing_run_name",
            "sequencing_run": "sequencing_run_name",
        },
        "derived_samples": {
            "child_name": "child_name",
            "parent_sample": "parent_sample",
            "kind": "kind",
            "tool": "tool",
            "cmd_template": "cmd_template",
            "params": "params",
        },
    }

    _REQUIRED_COLUMNS: Dict[str, List[str]] = {
        "construct": ["family", "name", "version", "sequence", "disp_name"],
        "buffer": ["name", "pH", "composition", "disp_name"],
        "sequencing_run": ["run_name", "date", "sequencer", "run_manager"],
        "samples": [
            "sample_name",
            "fq_dir",
            "r1_file",
            "r2_file",
            "reaction_group",
            "temperature",
            "replicate",
            "reaction_time",
            "probe",
            "probe_concentration",
            "rt_protocol",
            "treated",
            "buffer",
            "construct",
            "done_by",
        ],
    }

    def prepare(self, cfg: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Validates the presence of the 'create' section in the config
        and checks for the existence of specified file paths.
        """
        if self.name not in cfg:
            raise ValueError(f"Configuration must contain a '{self.name}' section.")
        
        create_cfg = dict(cfg[self.name])
        run_cfg = cfg.get("run", {})
        if not run_cfg.get("label"):
            raise ValueError("Configuration must contain a 'run.label'.")

        # --- Resolve sheet inputs if CSV paths were provided ---
        # A sheet path resolves against the config file; paths inside a sheet
        # resolve against the sheet (see nerd.utils.config).
        origin = getattr(cfg, "source_path", None)
        create_cfg = self._inflate_sheet_inputs(create_cfg, origin)

        # --- Validate paths ---
        # 1. Check fq_dir for each sample
        remote_directory_cache: Dict[Tuple[str, str], Set[str]] = {}
        for sample in create_cfg.get("samples", []):
            fq_dir_str = sample.get("fq_dir")
            if fq_dir_str:
                source = normalize_source(sample.get("fq_source"))
                sample["fq_source"] = source
                r1_name = str(sample.get("r1_file", ""))
                r2_name = str(sample.get("r2_file", ""))
                if source == SRA:
                    # Reserved source: accession resolution/pulling remains a placeholder.
                    continue
                if source == LOCAL:
                    fq_dir = resolve_relative(fq_dir_str, origin)
                    sample["fq_dir"] = fq_dir
                    require_dir(fq_dir, "fq_dir for sample '%s'" % sample.get("sample_name"))
                    r1_file, r2_file = local_fastq_paths(str(fq_dir), r1_name, r2_name)
                    if not r1_file.is_file():
                        raise FileNotFoundError(
                            "R1 file not found: %s (%s)" % (r1_file, describe_path(fq_dir, "fq_dir"))
                        )
                    if not r2_file.is_file():
                        raise FileNotFoundError(
                            "R2 file not found: %s (%s)" % (r2_file, describe_path(fq_dir, "fq_dir"))
                        )
                else:
                    profile = profile_for_source(source, cfg.get("executors") or {})
                    cache_key = (source, str(fq_dir_str))
                    available = remote_directory_cache.get(cache_key)
                    available = check_remote_fastqs(
                        str(fq_dir_str), (r1_name, r2_name), profile, available
                    )
                    remote_directory_cache[cache_key] = available

        # 3. Check nt_info csv if provided
        construct_cfg = create_cfg.get("construct") or {}
        if isinstance(construct_cfg, list):
            construct_iter: Iterable[Dict[str, Any]] = construct_cfg
        else:
            construct_iter = [construct_cfg]
        for item in construct_iter:
            if not item:
                continue
            nt_info_path_str = item.get("nt_info")
            if not nt_info_path_str:
                continue
            nt_info_path = resolve_relative(nt_info_path_str, origin)
            item["nt_info"] = nt_info_path
            require_file(nt_info_path, "nt_info for construct '%s'" % item.get("disp_name"))

        # 4. Ensure sequencing_run_name populated on samples if sequencing_run provided
        seqrun_section = create_cfg.get("sequencing_run")
        run_name = None
        if isinstance(seqrun_section, list):
            if seqrun_section:
                run_name = seqrun_section[0].get("run_name")
        elif isinstance(seqrun_section, dict):
            run_name = seqrun_section.get("run_name")
        if run_name:
            samples_block = create_cfg.get("samples") or []
            if isinstance(samples_block, dict):
                samples_block = [samples_block]
                create_cfg["samples"] = samples_block
            for sample in samples_block:
                if isinstance(sample, dict):
                    sample.setdefault("sequencing_run_name", run_name)

        log.debug("'create' task prepared with inputs from config.")
        return create_cfg, {}  # Return the 'create' block as inputs

    def _inflate_sheet_inputs(self, cfg_block: Dict[str, Any], origin: Optional[Path]) -> Dict[str, Any]:
        data = dict(cfg_block or {})

        # Normalize common aliases so callers can use pluralized keys.
        alias_map = {
            "constructs": "construct",
            "buffers": "buffer",
            "sequencing_runs": "sequencing_run",
            "sample": "samples",
        }
        for alias, canonical in alias_map.items():
            if alias in data and canonical not in data:
                data[canonical] = data.pop(alias)

        data["construct"] = self._maybe_load_sheet(
            section="construct",
            value=data.get("construct"),
            origin=origin,
            allow_multiple=True,
        )
        data["buffer"] = self._maybe_load_sheet(
            section="buffer",
            value=data.get("buffer"),
            origin=origin,
            allow_multiple=True,
        )
        data["sequencing_run"] = self._maybe_load_sheet(
            section="sequencing_run",
            value=data.get("sequencing_run"),
            origin=origin,
            allow_multiple=True,
        )
        data["samples"] = self._maybe_load_sheet(
            section="samples",
            value=data.get("samples"),
            origin=origin,
            allow_multiple=True,
        ) or []
        data["derived_samples"] = self._maybe_load_sheet(
            section="derived_samples",
            value=data.get("derived_samples"),
            origin=origin,
            allow_multiple=True,
        ) or []

        return data

    def _maybe_load_sheet(
        self,
        *,
        section: str,
        value: Any,
        origin: Optional[Path],
        allow_multiple: bool,
    ) -> Any:
        if isinstance(value, str):
            rows = self._load_sheet_rows(section, value, origin)
            if not rows:
                raise ValueError(f"Sheet '{value}' for '{section}' is empty.")
            if not allow_multiple and len(rows) > 1:
                log.warning(
                    "Sheet '%s' for '%s' contains %d rows; only the first will be used.",
                    value,
                    section,
                    len(rows),
                )
                return rows[0]
            return rows
        return value

    def _load_sheet_rows(self, section: str, path_str: str, origin: Optional[Path] = None) -> List[Dict[str, Any]]:
        """Read a creation sheet and resolve its path columns against the sheet."""
        resolved = require_file(
            resolve_relative(path_str, origin), "Sheet for '%s'" % section
        )
        sheet_path = resolved.resolve()

        rows: List[Dict[str, Any]] = []
        with resolved.open("r", newline="", encoding="utf-8-sig") as fh:
            sample = fh.read(8192)
            fh.seek(0)
            try:
                # Creation sheets support CSV and TSV only. Leaving Sniffer's
                # candidates unrestricted can make repeated data (for example,
                # ``remote_hpc:quest`` FASTQ sources) look like an arbitrary
                # letter is the delimiter.
                dialect = csv.Sniffer().sniff(sample, delimiters=",\t")
            except csv.Error:
                header = sample.splitlines()[0] if sample else ""
                dialect = csv.excel_tab if header.count("\t") > header.count(",") else csv.excel
            reader = csv.DictReader(fh, dialect=dialect)
            for raw_row in reader:
                normalized = self._normalize_row(section, raw_row)
                if not any(val not in (None, "", "NaN") for val in normalized.values()):
                    continue
                rows.append(self._resolve_row_paths(section, normalized, sheet_path))

        required = self._REQUIRED_COLUMNS.get(section)
        if required:
            missing = [
                req
                for req in required
                if any(req not in row or row[req] in (None, "") for row in rows)
            ]
            if missing:
                raise ValueError(
                    f"Sheet '{path_str}' for '{section}' is missing required columns or values: {missing}"
                )

        return rows

    @staticmethod
    def _resolve_row_paths(section: str, row: Dict[str, Any], sheet_path: Path) -> Dict[str, Any]:
        """Resolve a sheet row's path columns against the sheet's directory.

        Local ``fq_dir`` and construct ``nt_info`` are paths; a remote
        ``fq_dir`` names a directory on another host and is left as written.
        """
        if section == "samples" and row.get("fq_dir") and normalize_source(row.get("fq_source")) == LOCAL:
            row["fq_dir"] = resolve_relative(str(row["fq_dir"]), sheet_path)
        if section == "construct" and row.get("nt_info"):
            row["nt_info"] = resolve_relative(str(row["nt_info"]), sheet_path)
        return row

    def _normalize_row(self, section: str, row: Dict[str, Any]) -> Dict[str, Any]:
        header_map = self._HEADER_MAPS.get(section, {})
        normalized: Dict[str, Any] = {}
        for raw_key, raw_value in row.items():
            if raw_key is None:
                continue
            key_clean = raw_key.strip()
            if not key_clean:
                continue
            target_key = header_map.get(key_clean.lower(), header_map.get(key_clean, key_clean))
            value = raw_value
            if isinstance(value, str):
                value = value.strip()
                if value == "":
                    value = None
            normalized[target_key] = value
        if section == "samples" and not normalized.get("fq_source"):
            normalized["fq_source"] = LOCAL
        return normalized

    @staticmethod
    def _fetch_single_id(conn, sql: str, params: Tuple[Any, ...], context: str) -> Optional[int]:
        try:
            row = conn.execute(sql, params).fetchone()
        except Exception:
            log.exception("Failed to lookup %s", context)
            return None
        return int(row[0]) if row and row[0] is not None else None

    def _lookup_construct_id(self, conn, payload: Dict[str, Any]) -> Optional[int]:
        fields = ("family", "name", "version", "sequence", "disp_name")
        if any(payload.get(field) in (None, "") for field in fields):
            return None
        sql = (
            "SELECT id FROM meta_constructs "
            "WHERE family = ? AND name = ? AND version = ? AND sequence = ? AND disp_name = ?"
        )
        params = tuple(payload.get(field) for field in fields)
        return self._fetch_single_id(conn, sql, params, "construct by unique key")

    def _lookup_buffer_id(self, conn, payload: Dict[str, Any]) -> Optional[int]:
        fields = ("name", "pH", "composition", "disp_name")
        if any(payload.get(field) in (None, "") for field in fields):
            return None
        sql = (
            "SELECT id FROM meta_buffers "
            "WHERE name = ? AND pH = ? AND composition = ? AND disp_name = ?"
        )
        params = tuple(payload.get(field) for field in fields)
        return self._fetch_single_id(conn, sql, params, "buffer by unique key")

    def _lookup_seqrun_id(self, conn, payload: Dict[str, Any]) -> Optional[int]:
        fields = ("run_name", "date", "sequencer", "run_manager")
        if any(payload.get(field) in (None, "") for field in fields):
            return None
        sql = (
            "SELECT id FROM sequencing_runs "
            "WHERE run_name = ? AND date = ? AND sequencer = ? AND run_manager = ?"
        )
        params = tuple(payload.get(field) for field in fields)
        return self._fetch_single_id(conn, sql, params, "sequencing_run by unique key")

    def _write_ingest_log(self, run_dir: Path, created_log: Dict[str, List[Dict[str, Any]]]) -> None:
        run_dir = Path(run_dir)
        try:
            run_dir.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            log.warning("Unable to ensure run directory %s for creation log: %s", run_dir, exc)
            return

        sections = ["meta_constructs", "meta_buffers", "sequencing_runs", "samples"]
        summary = {section: len(created_log.get(section, [])) for section in sections}
        payload = {section: created_log.get(section, []) for section in sections}
        payload["summary"] = summary

        json_path = run_dir / "created_objects.json"
        text_path = run_dir / "created_objects.log"

        try:
            json_path.write_text(json.dumps(payload, indent=2, sort_keys=True))
        except Exception as exc:
            log.warning("Failed to write JSON creation log at %s: %s", json_path, exc)

        try:
            lines: List[str] = []
            for section in sections:
                entries = created_log.get(section, [])
                lines.append(f"{section}: {len(entries)}")
                for entry in entries:
                    lines.append(f"  - {json.dumps(entry, sort_keys=True)}")
                lines.append("")
            text_path.write_text("\n".join(lines).rstrip() + "\n")
            log.info("Created object log written to %s", text_path)
        except Exception as exc:
            log.warning("Failed to write text creation log at %s: %s", text_path, exc)


    def plan(self, ctx, inputs, params) -> Selection:
        def _names(section: str, *keys: str) -> List[str]:
            value = inputs.get(section) or []
            rows = [value] if isinstance(value, dict) else list(value)
            names = []
            for row in rows:
                if isinstance(row, dict):
                    names.append(str(next((row[key] for key in keys if row.get(key)), "?")))
            return names

        return Selection(workflow=self.name, items={
            "constructs": _names("construct", "disp_name", "name"),
            "buffers": _names("buffer", "disp_name", "name"),
            "sequencing_runs": _names("sequencing_run", "run_name"),
            "samples": _names("samples", "sample_name"),
            "derived_samples": _names("derived_samples", "child_name"),
        })

    def input_fingerprint(self, db, inputs) -> Optional[str]:
        """Sheet contents as loaded, nt_info file bytes and local FASTQ sizes."""
        from nerd.utils.hashing import Fingerprint

        fingerprint = Fingerprint("create").add(inputs)
        constructs = inputs.get("construct") or []
        for item in constructs if isinstance(constructs, list) else [constructs]:
            if isinstance(item, dict) and item.get("nt_info"):
                fingerprint.add_file(item["nt_info"])
        for sample in inputs.get("samples") or []:
            if not isinstance(sample, dict) or not sample.get("fq_dir"):
                continue
            if normalize_source(sample.get("fq_source")) != LOCAL:
                continue
            try:
                paths = local_fastq_paths(str(sample["fq_dir"]), str(sample.get("r1_file", "")),
                                          str(sample.get("r2_file", "")))
            except (OSError, ValueError):
                continue
            for path in paths:
                try:
                    fingerprint.add("fastq", str(path), path.stat().st_size)
                except OSError:
                    fingerprint.add("fastq", str(path), None)
        return fingerprint.hexdigest()

    @staticmethod
    def _fastq_problems(samples: Iterable[Dict[str, Any]]) -> List[str]:
        """Local FASTQ files that are missing or empty (remote sources are not read)."""
        problems: List[str] = []
        for sample in samples or []:
            if not sample.get("fq_dir") or normalize_source(sample.get("fq_source")) != LOCAL:
                continue
            try:
                paths = local_fastq_paths(str(sample["fq_dir"]), str(sample.get("r1_file", "")),
                                          str(sample.get("r2_file", "")))
            except (OSError, ValueError):
                continue
            for path in paths:
                try:
                    if path.stat().st_size == 0:
                        problems.append("%s: %s is empty" % (sample.get("sample_name"), path))
                except OSError:
                    problems.append("%s: %s is missing" % (sample.get("sample_name"), path))
        return problems

    def _qc_observations(self, ctx: TaskContext, samples: List[Dict[str, Any]]):
        """Time points and untreated controls per touched group; FASTQ problems."""
        from nerd import qc

        observations: List[Dict[str, Any]] = []
        entities: Dict[str, Dict[str, Any]] = {"rg": {}}
        labels: List[str] = []
        for sample in samples or []:
            label = sample.get("reaction_group")
            if label not in (None, "") and label not in labels:
                labels.append(label)
        for label in labels:
            rg_id = db_api.find_rg_id_by_label(ctx.db, label)
            if rg_id is None:
                continue
            entity = ("rg", rg_id)
            item = "rg %s" % label
            times = ctx.db.execute(
                "SELECT COUNT(DISTINCT reaction_time) FROM probe_reactions WHERE rg_id = ? AND treated = 1",
                (rg_id,),
            ).fetchone()[0]
            untreated = ctx.db.execute(
                "SELECT COUNT(*) FROM probe_reactions WHERE rg_id = ? AND treated = 0", (rg_id,),
            ).fetchone()[0]
            observations.append(qc.observe("group_time_points", int(times), item=item, entity=entity))
            observations.append(qc.observe("group_untreated_controls", int(untreated), item=item,
                                           entity=entity))
            entities["rg"][str(rg_id)] = {"label": str(label)}
        problems = self._fastq_problems(samples)
        observations.append(qc.observe(
            "fastq_missing_or_empty", len(problems),
            message="; ".join(problems[:10]) or None,
        ))
        return observations, entities

    def command(self, ctx, inputs: Dict[str, Any], params: Dict[str, Any]) -> Optional[str]:
        """
        This is a pure-Python task, so no shell command is executed.
        """
        return None

    def consume_outputs(self, ctx: TaskContext, inputs: Dict[str, Any], params: Dict[str, Any], run_dir: Path, task_id: Optional[int] = None):
        """
        Parses the 'create' config and writes the data to the database.
        """
        log.info("Consuming 'create' inputs and writing to the database.")

        try:
            # The 'inputs' are the contents of the 'create:' block from the YAML
            construct_entries_raw = inputs.get("construct")
            buffer_entries_raw = inputs.get("buffer")
            sequencing_run_data = inputs.get("sequencing_run")
            samples_data = inputs.get("samples", []) or []
            derived_data = inputs.get("derived_samples", []) or []
            default_construct_id: Optional[int] = None
            default_buffer_id: Optional[int] = None
            construct_cache: Dict[str, Optional[int]] = {}
            buffer_cache: Dict[str, Optional[int]] = {}
            seqrun_map: Dict[str, int] = {}
            sample_seqrun_pairs: List[Tuple[Dict[str, Any], int]] = []
            created_log: Dict[str, List[Dict[str, Any]]] = {
                "meta_constructs": [],
                "meta_buffers": [],
                "sequencing_runs": [],
                "samples": [],
            }
            sample_existing_map: Dict[Tuple[int, str, Optional[str]], Optional[int]] = {}

            if isinstance(samples_data, dict):
                samples_data = [samples_data]
            if isinstance(derived_data, dict):
                derived_data = [derived_data]

            with ctx.db: # Use the connection as a context manager for transactions
                construct_entries: List[Dict[str, Any]] = []
                if isinstance(construct_entries_raw, list):
                    construct_entries = [c for c in construct_entries_raw if c]
                elif isinstance(construct_entries_raw, dict) and construct_entries_raw:
                    construct_entries = [construct_entries_raw]

                if construct_entries:
                    log.info("Inserting %d construct definition(s).", len(construct_entries))
                    for entry in construct_entries:
                        payload = dict(entry)
                        nt_info_rel_raw = payload.get("nt_info")
                        nt_info_rel = str(nt_info_rel_raw).strip() if nt_info_rel_raw not in (None, "") else ""
                        if nt_info_rel:
                            # prepare() resolved nt_info against its config or sheet.
                            nt_info_path = Path(nt_info_rel)
                            try:
                                nt_rows: List[Dict[str, Any]] = db_api.prep_nt_rows(nt_info_path)
                                payload = {**payload, "nt_rows": nt_rows}
                                log.info("Loaded nt_info for construct %s from %s", payload.get("disp_name"), nt_info_path)
                                log.debug("nt_info rows extracted: count=%d", len(nt_rows))
                            except FileNotFoundError:
                                log.warning("nt_info file %s not found; using generated nucleotides for construct %s", nt_info_path, payload.get("disp_name"))
                            except Exception:
                                log.exception("Failed to read nt_info %s; using default nucleotide generation for construct %s", nt_info_path, payload.get("disp_name"))
                        else:
                            log.info("No nt_info provided for construct %s; using generated nucleotide rows.", payload.get("disp_name"))

                        existing_cid = self._lookup_construct_id(ctx.db, payload)
                        cid = db_api.upsert_construct(ctx.db, payload)
                        log.debug("Construct upserted with id=%s", cid)
                        if cid is not None:
                            status = "created" if existing_cid is None else "updated"
                            created_log["meta_constructs"].append(
                                {
                                    "disp_name": payload.get("disp_name"),
                                    "family": payload.get("family"),
                                    "name": payload.get("name"),
                                    "version": payload.get("version"),
                                    "id": cid,
                                    "status": status,
                                }
                            )
                            if default_construct_id is None:
                                default_construct_id = cid
                            disp = payload.get("disp_name")
                            if disp not in (None, ""):
                                construct_cache[str(disp).lower()] = cid

                buffer_entries: List[Dict[str, Any]] = []
                if isinstance(buffer_entries_raw, list):
                    buffer_entries = [b for b in buffer_entries_raw if b]
                elif isinstance(buffer_entries_raw, dict) and buffer_entries_raw:
                    buffer_entries = [buffer_entries_raw]

                if buffer_entries:
                    log.info("Inserting %d buffer definition(s).", len(buffer_entries))
                    for entry in buffer_entries:
                        payload = dict(entry)
                        existing_bid = self._lookup_buffer_id(ctx.db, payload)
                        bid = db_api.upsert_buffer(ctx.db, payload)
                        log.debug("Buffer upserted with id=%s", bid)
                        if bid is not None:
                            status = "created" if existing_bid is None else "updated"
                            created_log["meta_buffers"].append({
                                "name": payload.get("name"),
                                "disp_name": payload.get("disp_name"),
                                "pH": payload.get("pH"),
                                "id": bid,
                                "status": status,
                            })
                            if default_buffer_id is None:
                                default_buffer_id = bid
                            default_buffer_id = bid
                            buf_name = payload.get("name")
                            buf_disp = payload.get("disp_name")
                            if buf_name not in (None, ""):
                                buffer_cache[str(buf_name).lower()] = bid
                            if buf_disp not in (None, ""):
                                buffer_cache[str(buf_disp).lower()] = bid

                seqrun_payload: Optional[Dict[str, Any]] = None
                if isinstance(sequencing_run_data, list):
                    if sequencing_run_data:
                        seqrun_payload = sequencing_run_data[0]
                elif isinstance(sequencing_run_data, dict):
                    seqrun_payload = sequencing_run_data

                if isinstance(sequencing_run_data, list):
                    if sequencing_run_data:
                        log.info("Inserting %d sequencing run record(s).", len(sequencing_run_data))
                        for entry in sequencing_run_data:
                            payload = dict(entry)
                            if not payload:
                                continue
                            run_name = payload.get("run_name")
                            if run_name in (None, ""):
                                log.warning("Skipping sequencing run entry lacking 'run_name': %s", payload)
                                continue
                            existing_seqrun_id = self._lookup_seqrun_id(ctx.db, payload)
                            seqrun_id = db_api.upsert_sequencing_run(ctx.db, payload)
                            if seqrun_id is not None:
                                status = "created" if existing_seqrun_id is None else "updated"
                                created_log["sequencing_runs"].append(
                                    {
                                        "run_name": run_name,
                                        "date": payload.get("date"),
                                        "sequencer": payload.get("sequencer"),
                                        "run_manager": payload.get("run_manager"),
                                        "id": seqrun_id,
                                        "status": status,
                                    }
                                )
                                seqrun_map[str(run_name)] = seqrun_id
                                log.debug("Sequencing run '%s' upserted with id=%s", run_name, seqrun_id)
                elif isinstance(seqrun_payload, dict):
                    run_name = seqrun_payload.get("run_name")
                    if run_name not in (None, ""):
                        log.info("Inserting sequencing run: %s", run_name)
                        existing_seqrun_id = self._lookup_seqrun_id(ctx.db, seqrun_payload)
                        seqrun_id = db_api.upsert_sequencing_run(ctx.db, seqrun_payload)
                        if seqrun_id is not None:
                            status = "created" if existing_seqrun_id is None else "updated"
                            created_log["sequencing_runs"].append(
                                {
                                    "run_name": run_name,
                                    "date": seqrun_payload.get("date"),
                                    "sequencer": seqrun_payload.get("sequencer"),
                                    "run_manager": seqrun_payload.get("run_manager"),
                                    "id": seqrun_id,
                                    "status": status,
                                }
                            )
                            seqrun_map[str(run_name)] = seqrun_id
                            log.debug("Sequencing run '%s' upserted with id=%s", run_name, seqrun_id)

                if samples_data:
                    log.info("Inserting %d samples.", len(samples_data))

                    if len(seqrun_map) == 1:
                        default_run_name = next(iter(seqrun_map))
                        for sample in samples_data:
                            if isinstance(sample, dict):
                                sample.setdefault("sequencing_run_name", default_run_name)

                    grouped_samples: Dict[int, List[Dict[str, Any]]] = {}
                    for sample in samples_data:
                        if not isinstance(sample, dict):
                            continue
                        run_name = sample.get("sequencing_run_name")
                        if run_name in (None, ""):
                            if len(seqrun_map) == 1:
                                run_name = next(iter(seqrun_map))
                                sample["sequencing_run_name"] = run_name
                            else:
                                raise ValueError(
                                    f"Sample '{sample.get('sample_name')}' is missing 'sequencing_run_name' and multiple sequencing runs are available."
                                )
                        run_name_str = str(run_name)
                        seqrun_id = seqrun_map.get(run_name_str)
                        if seqrun_id is None:
                            seqrun_id = db_api.find_sequencing_run_id_by_name(ctx.db, run_name_str)
                            if seqrun_id is None:
                                raise ValueError(
                                    f"Sequencing run '{run_name_str}' not found. Provide it in the config or ingest it before adding samples."
                                )
                            seqrun_map[run_name_str] = seqrun_id
                        sample_name = sample.get("sample_name")
                        if sample_name in (None, ""):
                            raise ValueError("Sample entry is missing 'sample_name'.")
                        fq_dir_val = sample.get("fq_dir")
                        fq_source_val = normalize_source(sample.get("fq_source"))
                        sample["fq_source"] = fq_source_val
                        existing_sample_id = db_api.get_sample_id(
                            ctx.db, seqrun_id, sample_name, fq_dir_val, fq_source_val
                        )
                        sample_existing_map[(seqrun_id, str(sample_name), fq_dir_val or None)] = existing_sample_id
                        grouped_samples.setdefault(seqrun_id, []).append(sample)
                        sample_seqrun_pairs.append((sample, seqrun_id))

                    for seqrun_id, group in grouped_samples.items():
                        inserted = db_api.bulk_upsert_samples(ctx.db, seqrun_id, group)
                        log.debug("Upserted %d samples for seqrun_id=%s", inserted, seqrun_id)
                        for sample in group:
                            sample_name = sample.get("sample_name")
                            fq_dir_val = sample.get("fq_dir")
                            sample_id = db_api.get_sample_id(
                                ctx.db, seqrun_id, sample_name, fq_dir_val,
                                normalize_source(sample.get("fq_source")),
                            )
                            key = (seqrun_id, str(sample_name), fq_dir_val or None)
                            previous_id = sample_existing_map.get(key)
                            status = "created" if previous_id is None else "updated"
                            created_log["samples"].append(
                                {
                                    "sample_name": sample_name,
                                    "sequencing_run_name": sample.get("sequencing_run_name"),
                                    "seqrun_id": seqrun_id,
                                    "fq_dir": fq_dir_val,
                                    "id": sample_id,
                                    "status": status,
                                }
                            )

                # --- Optional: upsert derived_samples metadata (no FASTQs stored) ---
                if derived_data:
                    log.info("Inserting %d derived sample definitions.", len(derived_data))
                    for d in derived_data:
                        child_name = d.get("child_name")
                        parent_sample = d.get("parent_sample")
                        kind = d.get("kind")
                        tool = d.get("tool")
                        cmd_template = d.get("cmd_template")
                        params = d.get("params", {})

                        if not all([child_name, parent_sample, kind, tool, cmd_template]):
                            raise ValueError("derived_samples entries must include child_name, parent_sample, kind, tool, cmd_template")

                        # Resolve parent sample id; prefer current seqrun if provided, else global by name
                        parent_id = None
                        for _, seq_id in sample_seqrun_pairs:
                            parent_id = db_api.get_sample_id(ctx.db, seq_id, parent_sample)
                            if parent_id is not None:
                                break
                        if parent_id is None:
                            parent_id = db_api.get_sample_id_by_name(ctx.db, parent_sample)
                        if parent_id is None:
                            raise ValueError(f"Could not resolve parent sample '{parent_sample}' in sequencing_run for derived sample '{child_name}'")

                        ds_id = db_api.upsert_derived_sample(
                            ctx.db, parent_id, child_name, kind, tool, cmd_template, params
                        )
                        log.debug("Upserted derived_sample id=%s for child '%s' (parent s_id=%s)", ds_id, child_name, parent_id)
                # Only link probing_reactions when actual parent samples are provided
                if samples_data:
                    # Map user reaction_group labels to numeric rg_ids for this import
                    rg_labels = [s.get("reaction_group") for s in samples_data]
                    if any(lbl is None for lbl in rg_labels):
                        raise ValueError("Each sample must have a 'reaction_group' label in the YAML.")
                    unique_labels = []
                    seen = set()
                    for lbl in rg_labels:
                        if lbl not in seen:
                            unique_labels.append(lbl)
                            seen.add(lbl)

                    # Resolve each label to an rg_id, reusing existing ids if present
                    max_rg = db_api.get_max_reaction_group_id(ctx.db)
                    next_rg = max_rg
                    label_to_rgid = {}
                    for lbl in unique_labels:
                        existing = db_api.find_rg_id_by_label(ctx.db, lbl)
                        if existing is not None:
                            label_to_rgid[lbl] = existing
                        else:
                            next_rg += 1
                            label_to_rgid[lbl] = next_rg

                    # Ensure a reaction_groups row exists for each rg_id/label
                    for lbl, rgid in label_to_rgid.items():
                        db_api.upsert_reaction_group(ctx.db, rgid, lbl)

                    # For each sample, insert probing_reaction and pair in reaction_groups
                    for s, seq_id in sample_seqrun_pairs:
                        sample_name = s.get("sample_name")
                        fq_dir = s.get("fq_dir")
                        s_id = db_api.get_sample_id(
                            ctx.db, seq_id, sample_name, fq_dir,
                            normalize_source(s.get("fq_source")),
                        )
                        if s_id is None:
                            raise ValueError(f"Could not resolve sequencing sample id for name='{sample_name}', fq_dir='{fq_dir}'")

                        # Resolve construct for this sample
                        construct_ref = s.get("construct")
                        local_construct_id = default_construct_id
                        if construct_ref not in (None, ""):
                            key = str(construct_ref).lower()
                            if key not in construct_cache:
                                construct_cache[key] = db_api.get_construct_id_by_disp_name(ctx.db, construct_ref)
                            local_construct_id = construct_cache.get(key)

                        if local_construct_id is None:
                            ref_msg = construct_ref or "<unspecified>"
                            raise ValueError(
                                f"Sample '{sample_name}' references construct '{ref_msg}', but no matching construct was found. "
                                "Create or import that construct (by disp_name) before adding samples."
                            )

                        # Resolve buffer for this sample
                        buffer_ref = s.get("buffer")
                        local_buffer_id = default_buffer_id
                        if buffer_ref not in (None, ""):
                            key = str(buffer_ref).lower()
                            if key not in buffer_cache:
                                buffer_cache[key] = db_api.get_buffer_id_by_name_or_disp(ctx.db, buffer_ref)
                            local_buffer_id = buffer_cache.get(key)

                        if local_buffer_id is None:
                            ref_msg = buffer_ref or "<unspecified>"
                            raise ValueError(
                                f"Sample '{sample_name}' references buffer '{ref_msg}', but no matching buffer was found. "
                                "Create or import that buffer (by disp_name or name) before adding samples."
                            )

                        reaction = {
                            "temperature": int(s.get("temperature")),
                            "replicate": int(s.get("replicate")),
                            "reaction_time": float(s.get("reaction_time")),
                            "probe_concentration": float(s.get("probe_concentration")),
                            "probe": str(s.get("probe")),
                            "rt_protocol": str(s.get("rt_protocol")),
                            "done_by": str(s.get("done_by", "NO_DONEBY")),
                            "treated": int(s.get("treated", 1)),
                            "buffer_id": int(local_buffer_id),
                            "construct_id": int(local_construct_id),
                            "rg_id": int(label_to_rgid[s.get("reaction_group")]),
                            "s_id": int(s_id),
                        }

                        rxn_id = db_api.insert_probing_reaction(ctx.db, reaction)
                        if rxn_id is None:
                            raise RuntimeError(f"Failed to insert probing_reaction for sample '{sample_name}'")

                        log.debug("Inserted reaction id=%s into group rg_id=%s (label=%s)", rxn_id, reaction["rg_id"], s.get("reaction_group"))
            
            self._write_ingest_log(run_dir, created_log)
            log.info("'create' task consumption completed successfully.")

        except Exception as e:
            log.exception("An error occurred during the 'create' task consumption: %s", e)
            # Re-raise the exception to ensure the task is marked as failed
            raise

        # Pure-Python ingestion; no external command required. An unresolved
        # reference or a failed row aborts the import, so a finished run has
        # none; only real created/updated counts are reported.
        counts: Dict[str, int] = {}
        names = {"meta_constructs": "constructs", "meta_buffers": "buffers",
                 "sequencing_runs": "sequencing_runs", "samples": "samples"}
        for section, public_name in names.items():
            entries = created_log.get(section, [])
            counts[public_name + "_created"] = sum(1 for item in entries if item.get("status") == "created")
            counts[public_name + "_updated"] = sum(1 for item in entries if item.get("status") == "updated")
        processed = sum(len(v) for v in created_log.values()) + len(derived_data)
        # The current helper does not distinguish inserted from updated derived samples.
        counts["derived_samples_processed"] = len(derived_data)
        counts.update({"attempted": processed, "succeeded": processed, "failed": 0, "skipped": 0})
        observations, entities = self._qc_observations(ctx, samples_data)
        return {"counts": counts, "checks": observations, "entities": entities, "artifacts": [
            {"kind": "ingest_json", "path": str(run_dir / "created_objects.json")},
            {"kind": "ingest_log", "path": str(run_dir / "created_objects.log")},
        ]}
