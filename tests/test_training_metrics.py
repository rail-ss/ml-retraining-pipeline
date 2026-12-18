from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.training.automl import fold_metrics
from src.training.metrics import choose_threshold, choose_variant, evaluate, interval, probability


def test_student_interval_excludes_summary():
    table = pd.DataFrame({"F1": [.4, .5, .6, .7, .8, 0, 0], "AUC": [.75] * 7},
                         index=[0, 1, 2, 3, 4, "Mean", "Std"])
    values = fold_metrics(table)
    margin = 2.776445105 * np.sqrt(.025 / 5)
    assert values["f1_mean"] == pytest.approx(.6)
    assert values["f1_std"] == pytest.approx(np.sqrt(.025))
    assert values["f1_low"] == pytest.approx(.6 - margin)
    assert values["f1_high"] == pytest.approx(.6 + margin)
    assert values["auc_low"] == values["auc_high"] == .75
    with pytest.raises(ValueError):
        fold_metrics(table.iloc[1:])


@pytest.mark.parametrize("values", [[1], [1, np.nan], [1, np.inf]])
def test_invalid_interval(values):
    with pytest.raises(ValueError):
        interval(values)


@pytest.mark.parametrize("after,result", [(.5, "original"), (.49, "original"), (.501, "tuned")])
def test_strict_improvement(after, result):
    assert choose_variant(.5, after) == result


def test_positive_not_winning_class():
    model = SimpleNamespace(classes_=[1, 0], predict_proba=lambda x: [[.1, .9], [.3, .7]])
    scores = probability(model, [0, 1])
    np.testing.assert_array_equal(scores, [.1, .3])
    threshold, curve = choose_threshold([0, 1], scores)
    assert threshold == .3 and len(curve["f1"]) == 99
    assert evaluate([0, 1], scores, threshold) == {"f1": 1, "auc": 1, "f1_at_05": 0}
    assert choose_threshold([0, 1], np.array([.1, .9]))[0] == .5


@pytest.mark.parametrize("classes,values", [([0, 2], [.4, .6]), ([1, 0], [1.1, -.1]),
                                            ([0, 1], [.2, np.nan]), ([0, 1], [.4, .4])])
def test_bad_proba(classes, values):
    with pytest.raises(ValueError):
        probability(SimpleNamespace(classes_=classes, predict_proba=lambda x: [values]), [0])
