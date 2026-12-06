"""
Base interfaces and registry helpers for probe timecourse fitting engines.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, List, Literal, Mapping, MutableMapping, Optional, Sequence, Type

from nerd.specs.base import NoOptions, StrictModel, opt


@dataclass(slots=True)
class NucleotideSeries:
    """
    Observed timecourse data for a single nucleotide site.
    """

    nt_id: int
    timepoints: Sequence[float]
    fmod_values: Sequence[float]
    metadata: MutableMapping[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class TimecourseRequest:
    """
    Inputs supplied to a timecourse engine.
    """

    rg_id: int
    rounds: Sequence[str]
    nucleotides: Sequence[NucleotideSeries]
    global_metadata: MutableMapping[str, Any] = field(default_factory=dict)
    options: MutableMapping[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class PerNucleotideFit:
    """
    Parameters and diagnostics produced for a single nucleotide.
    """

    nt_id: int
    valtype: str
    params: MutableMapping[str, Any] = field(default_factory=dict)
    diagnostics: MutableMapping[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RoundResult:
    """
    Normalized payload for one fitting round.
    """

    round_id: str
    status: str
    per_nt: Sequence[PerNucleotideFit] = field(default_factory=tuple)
    global_params: MutableMapping[str, Any] = field(default_factory=dict)
    qc_metrics: MutableMapping[str, Any] = field(default_factory=dict)
    notes: Optional[str] = None


@dataclass(slots=True)
class TimecourseResult:
    """
    Canonical output from a timecourse engine.
    """

    engine: str
    engine_version: str
    metadata: MutableMapping[str, Any] = field(default_factory=dict)
    rounds: Sequence[RoundResult] = field(default_factory=tuple)
    artifacts: MutableMapping[str, Any] = field(default_factory=dict)


class GlobalFilters(StrictModel):
    """Which sites the global (shared kdeg) round uses."""

    bases: Optional[List[str]] = opt(None, "Bases to include (overrides global_selection), e.g. [A, C].")
    r2_threshold: Optional[float] = opt(None, "Minimum per-site R^2 from round 1 for a site to enter the global fit.")


class TimecourseOptions(StrictModel):
    """Options every timecourse engine accepts (``timecourse.engine_options``)."""

    RENAMED: ClassVar[Dict[str, str]] = {
        "kdeg_initial": "initial_kdeg",
        "log_kdeg_initial": "initial_log_kdeg",
    }

    initial_kdeg: Optional[float] = opt(
        None, "Starting kdeg for the fits (translated to log space internally).", units="1/s")
    initial_log_kdeg: Optional[float] = opt(
        None, "Starting ln(kdeg); wins over initial_kdeg.", units="ln(1/s)")
    initialize_kdeg_arrhenius: Optional[str] = opt(
        None, "target_label of a tempgrad Arrhenius fit (optionally res_...:LABEL); its kdeg at each reaction group's "
        "temperature becomes initial_kdeg.")
    constrained_kdeg: Optional[float] = opt(
        None, "kdeg to hold fixed in the constrained round when no global fit is available.", units="1/s")
    constrained_log_kdeg: Optional[float] = opt(
        None, "ln(kdeg) to hold fixed in the constrained round; wins over constrained_kdeg.", units="ln(1/s)")
    global_selection: Optional[Literal["ac_only", "acg_only", "all"]] = opt(
        None, "Bases used by the global round: ac_only, acg_only or all.")
    global_filters: Optional[GlobalFilters] = opt(None, "Site filters for the global round.")


class TimecourseEngine(abc.ABC):
    """Abstract base class for probe timecourse engines."""

    name: str = "abstract"
    #: False for registered placeholders that cannot fit data yet; tasks refuse them.
    available: bool = True
    #: The ``timecourse.engine_options`` this engine accepts.
    OPTIONS: ClassVar[Type[StrictModel]] = NoOptions

    def __init__(self, **kwargs: Any) -> None:
        self._options: Dict[str, Any] = dict(kwargs)

    @abc.abstractmethod
    def run(self, request: TimecourseRequest) -> TimecourseResult:
        """Execute the engine for a reaction group."""
        raise NotImplementedError

    def options(self) -> Dict[str, Any]:
        """Return engine configuration for diagnostics."""
        return dict(self._options)


_REGISTRY: Dict[str, type[TimecourseEngine]] = {}


def register_timecourse_engine(cls: type[TimecourseEngine]) -> type[TimecourseEngine]:
    """Decorator to register an engine class by name."""
    key = getattr(cls, "name", "") or cls.__name__
    norm = key.strip().lower()
    if not norm:
        raise ValueError(f"Cannot register timecourse engine with empty name: {cls}")
    if norm in _REGISTRY and _REGISTRY[norm] is not cls:
        raise ValueError(f"Timecourse engine '{norm}' already registered")
    _REGISTRY[norm] = cls
    return cls


def load_timecourse_engine(name: str, **kwargs: Any) -> TimecourseEngine:
    """Instantiate a registered timecourse engine."""
    norm = (name or "").strip().lower()
    if not norm:
        raise ValueError("Engine name is required.")
    try:
        cls = _REGISTRY[norm]
    except KeyError as exc:  # noqa: B904
        raise ValueError(f"Unknown timecourse engine: {name}") from exc
    return cls(**kwargs)


def available_timecourse_engines() -> Dict[str, type[TimecourseEngine]]:
    """Return the registered engines."""
    return dict(_REGISTRY)
