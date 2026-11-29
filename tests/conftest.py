import pandas as pd
import pytest

from src.data import FEATURES, LABEL


@pytest.fixture
def samples():
    frame = pd.DataFrame({key: [1.0, 2.0, 3.0, 4.0] for key in FEATURES})
    frame[LABEL] = [0, 1, 0, 1]
    frame.loc[0, "Sulfate"] = None
    return frame
