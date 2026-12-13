"""Test the deterministic baseline on small synthetic inputs."""

import pytest

from groundwork.baselines.overlap import choose_threshold, evaluate, overlap, score_file
from groundwork.data.split import build_dataset


def test_overlap_ignores_case_punctuation_and_duplicates():
    assert overlap("Patient reports fever.", "patient reports nausea, nausea!") == 2 / 3
    assert overlap("No cough.", "Cough.") == 1
    assert overlap("No cough.", "Fever.") == 0
    with pytest.raises(ValueError):
        overlap("No cough.", "...")


def test_only_scores_below_threshold_are_flagged():
    scores = [(0.1, True), (0.2, False), (0.5, True), (0.6, False)]
    result = evaluate(scores, threshold=0.5)
    assert result["tp"] == result["fp"] == result["fn"] == result["tn"] == 1


def test_threshold_ties_use_lowest_cutoff():
    assert choose_threshold([(0.5, True), (0.9, False)]) == 0.55


def test_both_error_types_count_as_positive(tmp_path):
    build_dataset(tmp_path)
    scores = score_file(tmp_path / "splits/validation.jsonl")
    assert len(scores) == 1200
    assert sum(is_error for score, is_error in scores) == 400
