import numpy as np
import pandas as pd
import pytest

from src.data.prepare import FEATURES
from src.training.features import credit_history


def test_history_is_local_and_aligned():
    frame = pd.DataFrame(1, index=[8, 2], columns=FEATURES)
    frame["BILL_AMT2"] = [100, -100]
    frame["PAY_AMT1"] = [25, 0]
    frame["LIMIT_BAL"] = [1000.5, 800.2]
    frame["PAY_0"] = [0, 3]
    result = credit_history(frame)
    assert result.loc[8, "recent_coverage"] == .25
    assert result.loc[2, "recent_coverage"] == 1
    assert result.loc[8, "recent_usage"] == pytest.approx(1 / 1000.5)
    assert result.loc[8, "months_late"] == 5
    assert result.loc[2, "months_two_plus"] == 1
    assert np.isfinite(result.to_numpy()).all()
    pd.testing.assert_frame_equal(result.iloc[:1], credit_history(frame.iloc[:1]))
    pd.testing.assert_frame_equal(result[list(FEATURES)], frame)
