"""Calibrated stage scorers."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def make_scorer(seed):
    """Standardised logistic regression with cross-validated L2 strength."""
    return make_pipeline(
        StandardScaler(),
        LogisticRegressionCV(Cs=[0.01, 0.1, 1.0, 10.0], cv=5, max_iter=2000, scoring="neg_log_loss", random_state=seed),
    )


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def fit_scorers(X, y, tr, seed, oof=True):
    """Fit one scorer per stage on rows tr; also return 5-fold out-of-fold scores on tr."""
    kf = KFold(5, shuffle=True, random_state=seed)
    p, p_oof = {}, {}
    for k in sorted(X):
        m = make_scorer(seed).fit(X[k][tr], y[tr])
        p[k] = m.predict_proba(X[k])[:, 1]
        if oof:
            p_oof[k] = cross_val_predict(make_scorer(seed), X[k][tr], y[tr], cv=kf, method="predict_proba")[:, 1]
    return p, p_oof
