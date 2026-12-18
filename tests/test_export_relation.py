import pytest

from docvision.training.export_relation import relation_macros, render


def _result(split="validation"):
    return {
        "split": split,
        "heuristic": {
            "relation": {"f1": 0.883},
            "flags": {"tp": 26, "fp": 15, "fn": 2},
        },
        "seeds": {"13": {"flags": {"tp": 20, "fp": 15, "fn": 3}}},
        "relation_f1_mean": 0.902,
    }


def test_macros_follow_the_counts():
    macros = relation_macros(_result())

    assert macros["RowRelationF"] == "88.3"
    assert macros["HeadRelationF"] == "90.2"
    assert (macros["RowFlagPrecision"], macros["RowFlagRecall"]) == ("63.4", "92.9")
    assert (macros["HeadFlagPrecision"], macros["HeadFlagRecall"]) == ("57.1", "87.0")
    assert (macros["RowErroneous"], macros["HeadErroneous"]) == (28, 23)
    assert (macros["RowAlarms"], macros["HeadAlarms"]) == (41, 35)


def test_names_are_valid_latex_commands():
    macros = relation_macros(_result())

    assert all(name.isalpha() for name in macros)
    assert "\\newcommand{\\RowAlarms}{41}" in render(macros, "run")


def test_test_split_results_are_rejected():
    with pytest.raises(ValueError, match="validation"):
        relation_macros(_result("test"))
