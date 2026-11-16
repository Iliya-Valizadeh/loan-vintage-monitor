"""The two models: a WoE scorecard (see scorecard.py) and LightGBM."""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
import numpy.typing as npt
import pandas as pd

from . import config as C
from .data import CATEGORICAL, FEATURES

Array = npt.NDArray[np.float64]


class LgbmModel:
    """LightGBM with native categorical handling. Not class weighted, so its scores are
    already close to default rates. Settings are fixed in config.py."""

    def __init__(self) -> None:
        self.categories: dict[str, list[str]] = {}
        self.clf: Any = lgb.LGBMClassifier(
            **C.LGBM_PARAMS, random_state=C.SEED, n_jobs=-1, verbose=-1
        )

    def _frame(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[FEATURES].copy()
        for c in CATEGORICAL:
            col = X[c].astype("object")
            known = col.where(col.isin(self.categories[c]))
            X[c] = pd.Categorical(known, categories=self.categories[c])
        return X

    def fit(self, df: pd.DataFrame) -> LgbmModel:
        for c in CATEGORICAL:
            self.categories[c] = sorted(df[c].dropna().astype(str).unique())
        self.clf.fit(self._frame(df), df["bad"].to_numpy())
        return self

    def predict_pd(self, df: pd.DataFrame) -> Array:
        return np.asarray(self.clf.predict_proba(self._frame(df))[:, 1], dtype=np.float64)
