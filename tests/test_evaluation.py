"""Check the metric formulas against known counts."""

import pytest

from groundwork.evaluation.metrics import classification_metrics


def test_precision_recall_and_f1():
    result = classification_metrics(tp=80, fp=10, fn=20, tn=30)
    assert result["precision"] == pytest.approx(80 / 90)
    assert result["recall"] == pytest.approx(80 / 100)
    assert result["f1"] == pytest.approx(160 / 190)


def test_no_flags_or_errors():
    result = classification_metrics(tp=0, fp=0, fn=0, tn=10)
    assert result["precision"] == result["recall"] == result["f1"] == 0
