# nerd/utils/config.py
"""
Configuration loading and the one path rule.

A relative path resolves against the directory of the file it is written in:
the YAML config for config values, and the CSV sheet for values inside a
sheet. There is no other base (no cwd, no output directory, no search roots).
"""

from copy import deepcopy
import yaml
from pathlib import Path
from typing import Dict, Any, Optional, Union

from nerd.errors import PathError


class ConfigPathError(PathError):
    """A path in a config or sheet that nerd cannot use."""


class ResolvedPath(str):
    """An absolute path string that remembers how it was written and where.

    It behaves exactly like ``str`` (it is stored in the database, dumped to
    YAML and JSON as a plain string) but keeps ``written`` and ``origin`` so
    errors can name the value as written and the file it came from.
    """

    written: str
    origin: Optional[str]

    def __new__(cls, absolute: str, written: str = "", origin: Optional[Path] = None):
        obj = super().__new__(cls, absolute)
        obj.written = written or absolute
        obj.origin = str(origin) if origin is not None else None
        return obj

    def __reduce__(self):
        return (ResolvedPath, (str(self), self.written, self.origin))

    def __deepcopy__(self, memo):
        return self


yaml.SafeDumper.add_representer(ResolvedPath, yaml.representer.SafeRepresenter.represent_str)
yaml.Dumper.add_representer(ResolvedPath, yaml.representer.SafeRepresenter.represent_str)


def resolve_relative(value: Union[str, Path], origin_file: Optional[Union[str, Path]]) -> ResolvedPath:
    """Resolve ``value`` against the directory of ``origin_file``.

    Absolute values (after ``~`` expansion) are kept. A relative value with no
    known origin file is an error: nerd never falls back to the working
    directory.
    """
    if isinstance(value, ResolvedPath):
        return value
    written = str(value)
    path = Path(written).expanduser()
    origin = Path(origin_file).expanduser().resolve() if origin_file else None
    if not path.is_absolute():
        if origin is None:
            raise ConfigPathError(
                "Relative path '%s' has no source file to resolve against. Relative paths "
                "resolve against the directory of the YAML config or CSV sheet they are "
                "written in; load the config from a file or write an absolute path." % written
            )
        path = origin.parent / path
    return ResolvedPath(str(path.resolve()), written, origin)


def describe_path(path: Union[str, Path], what: str = "Path") -> str:
    """Return '<what> '<written>' (in <origin>) resolves to <absolute>'."""
    absolute = str(path)
    written = getattr(path, "written", None) or absolute
    origin = getattr(path, "origin", None)
    if origin:
        return "%s '%s' in %s resolves to %s" % (what, written, origin, absolute)
    return "%s '%s' resolves to %s" % (what, written, absolute)


def missing_path_message(path: Union[str, Path], what: str = "Path") -> str:
    """The standard error for a path that does not exist."""
    return (
        "%s, which does not exist. Relative paths resolve against the directory of "
        "the file they are written in." % describe_path(path, what)
    )


def require_file(path: Union[str, Path], what: str = "File") -> Path:
    if not Path(str(path)).is_file():
        raise FileNotFoundError(missing_path_message(path, what))
    return Path(str(path))


def require_dir(path: Union[str, Path], what: str = "Directory") -> Path:
    if not Path(str(path)).is_dir():
        raise FileNotFoundError(missing_path_message(path, what))
    return Path(str(path))


class LoadedConfig(dict):
    """A config mapping that retains its source and pre-normalization values."""

    def __init__(self, data: Dict[str, Any], source_path: Path):
        super().__init__(data)
        self.source_path = source_path
        self.base_dir = source_path.parent
        self.hash_data = deepcopy(data)


# String values under these keys are paths, anywhere in the config.
_PATH_KEYS = {
    "output_dir", "fq_dir", "nt_info", "path", "script_path",
    "shapemapper_path", "sif_path", "cache_dir", "samples_file", "kinetic_data_dir",
}
# List items under these keys are paths.
_PATH_LIST_KEYS = {"samples_file"}
# Keys that are paths only inside one section (a sheet given in place of
# inline records); elsewhere (filters, rows) the same names hold identifiers.
_SECTION_PATH_KEYS = {
    "create": {"samples", "constructs", "buffers", "additives", "probes", "sequencing_runs", "reaction_groups",
               "derived_samples"},
    "nmr_create": {"reactions"},
}
# Mappings whose string values are paths: an NMR reaction's ``trace_files`` maps a
# role to a path (string form) or to ``{path: ..., species: ...}``.
_PATH_VALUE_MAPPINGS = {"trace_files"}
_REMOVED_KEYS = {
    "search_roots": (
        "search_roots is no longer supported. Write each path relative to the "
        "config file that contains it instead: for example, search root "
        "'../demo_data' plus trace path 'nmr/a.csv' becomes '../demo_data/nmr/a.csv'. "
        "Fit configs need no paths at all; they read the absolute trace paths "
        "the create task stored in the inputs store."
    ),
}


def _is_path_key(key: str, section: str, where: str) -> bool:
    if key in _PATH_KEYS or key.endswith("_path"):
        return True
    # Section keys count only directly under the section (create.construct),
    # not inside inline records (create.samples[0].construct is a name).
    return key in _SECTION_PATH_KEYS.get(section, ()) and where == "%s.%s" % (section, key)


def _normalize_paths(value: Any, origin: Path, key: str = "", section: str = "",
                     where: str = "") -> Any:
    if isinstance(value, dict):
        result = {}
        for child_key, child in value.items():
            name = str(child_key)
            here = "%s.%s" % (where, name) if where else name
            if name in _REMOVED_KEYS:
                raise ConfigPathError("%s (found at %s in %s)" % (_REMOVED_KEYS[name], here, origin))
            child_section = section or name
            if key in _PATH_VALUE_MAPPINGS and isinstance(child, str):
                result[child_key] = _absolute(child, origin)
            else:
                result[child_key] = _normalize_paths(child, origin, name, child_section, here)
        return result
    if isinstance(value, list):
        if key in _PATH_LIST_KEYS:
            return [_absolute(item, origin) if isinstance(item, str) else item for item in value]
        return [
            _normalize_paths(item, origin, "", section, "%s[%d]" % (where, index))
            for index, item in enumerate(value)
        ]
    if isinstance(value, str) and _is_path_key(key, section, where):
        return _absolute(value, origin)
    return value


def _absolute(value: str, origin: Path) -> Any:
    if not value.strip():
        return value
    return resolve_relative(value, origin)


def resolved_paths(value: Any, prefix: str = "") -> Dict[str, ResolvedPath]:
    """Every path the resolver rewrote, keyed by its dotted config location."""
    found: Dict[str, ResolvedPath] = {}
    if isinstance(value, dict):
        for key, child in value.items():
            found.update(resolved_paths(child, "%s.%s" % (prefix, key) if prefix else str(key)))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            found.update(resolved_paths(child, "%s[%d]" % (prefix, index)))
    elif isinstance(value, ResolvedPath):
        found[prefix] = value
    return found


def output_dir_for(cfg: Dict[str, Any]) -> Path:
    """The absolute ``run.output_dir``, defaulting to ``nerd_output`` next to the config."""
    run = cfg.get("run") or {}
    value = run.get("output_dir") if isinstance(run, dict) else None
    origin = getattr(cfg, "source_path", None)
    if value in (None, ""):
        if origin is None:
            raise ConfigPathError(
                "run.output_dir is not set and the config has no source file; set "
                "run.output_dir to an absolute path or run inside a nerd experiment."
            )
        value = "nerd_output"
    return Path(resolve_relative(str(value), origin))


def load_config(path: Union[str, Path]) -> LoadedConfig:
    """
    Loads a YAML configuration file and resolves its relative paths against
    the file's directory.

    Args:
        path: The path to the YAML file.

    Returns:
        A dictionary containing the configuration.
    """
    source_path = Path(path).expanduser().resolve()
    with source_path.open('r') as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise TypeError("Configuration root must be a mapping.")
    # A 0.2 workflow block (probe_timecourse:, tempgrad_fit:, drop:) is an
    # error naming its replacement, like any old key spelling.
    from nerd.specs.workflows import check_root_sections

    check_root_sections(raw)
    loaded = LoadedConfig(raw, source_path)
    loaded.update(_normalize_paths(raw, source_path))
    return loaded
