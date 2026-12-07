"""Coverage for ViennaRNA-backed Web UI structure prediction."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from nerd.webui.structure import (
    StructurePredictionError, normalize_rna_sequence, predict_mfe_structure,
)


def test_normalize_rna_sequence_compacts_and_converts_dna():
    assert normalize_rna_sequence(" acg t\n") == "ACGU"


def test_normalize_rna_sequence_rejects_unsupported_characters():
    with pytest.raises(StructurePredictionError, match=r"unsupported characters: - X"):
        normalize_rna_sequence("AC-X")


def test_predict_mfe_structure_uses_viennarna_bindings(monkeypatch):
    calls = []

    class FakeFoldCompound:
        def mfe(self):
            return "((..))", -2.75

    def fold_compound(sequence):
        calls.append(sequence)
        return FakeFoldCompound()

    monkeypatch.setitem(sys.modules, "RNA", SimpleNamespace(fold_compound=fold_compound))

    assert predict_mfe_structure("ACGCGT") == {
        "sequence": "ACGCGU",
        "structure": "((..))",
        "energy_kcal_mol": -2.75,
        "method": "ViennaRNA MFE",
    }
    assert calls == ["ACGCGU"]
