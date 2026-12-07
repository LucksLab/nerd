"""RNA secondary-structure prediction helpers for the Web UI."""

from __future__ import annotations

from typing import Any, Dict


class StructurePredictionError(RuntimeError):
    """Raised when an RNA structure cannot be predicted."""


def normalize_rna_sequence(sequence: str) -> str:
    """Return a compact uppercase RNA sequence suitable for ViennaRNA."""
    normalized = "".join(str(sequence).split()).upper().replace("T", "U")
    if not normalized:
        raise StructurePredictionError("The construct does not have a sequence.")
    invalid = sorted(set(normalized) - set("ACGUNRYKMSWBDHV"))
    if invalid:
        raise StructurePredictionError(
            "The sequence contains unsupported characters: %s." % " ".join(invalid)
        )
    return normalized


def predict_mfe_structure(sequence: str) -> Dict[str, Any]:
    """Predict a minimum-free-energy structure with the ViennaRNA bindings."""
    normalized = normalize_rna_sequence(sequence)
    try:
        import RNA  # type: ignore[import-not-found]
    except ImportError as exc:
        raise StructurePredictionError(
            "ViennaRNA is not installed, so MFE prediction is unavailable. Paste a dot-bracket structure instead, or install ViennaRNA yourself (pip install ViennaRNA)."
        ) from exc

    try:
        fold_compound = RNA.fold_compound(normalized)
        structure, energy = fold_compound.mfe()
    except Exception as exc:
        raise StructurePredictionError("ViennaRNA could not fold this sequence: %s" % exc) from exc

    if len(structure) != len(normalized):
        raise StructurePredictionError("ViennaRNA returned a structure with the wrong length.")
    return {
        "sequence": normalized,
        "structure": structure,
        "energy_kcal_mol": float(energy),
        "method": "ViennaRNA MFE",
    }
