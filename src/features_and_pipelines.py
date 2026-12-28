import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from data_utils import MORPH_COLS

PRUNED_COLS = [c for c in MORPH_COLS if c not in ("Kipps.Distance", "Secondary1")]


class BeakRatioAdder(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X_out = X.copy()
        X_out["relative_beak_length"] = X_out["Beak.Length_Culmen"] / np.cbrt(X_out["Mass"])
        X_out["beak_depth_ratio"] = X_out["Beak.Depth"] / X_out["Beak.Length_Nares"]
        X_out["beak_width_ratio"] = X_out["Beak.Width"] / X_out["Beak.Length_Nares"]
        return X_out


def build_pipeline(model, add_ratios=False, use_scaling=True):
    steps = []

    if add_ratios:
        steps.append(("ratios", BeakRatioAdder()))

    if use_scaling:
        steps.append(("log1p", FunctionTransformer(np.log1p, validate=False)))
        steps.append(("scaler", StandardScaler()))

    steps.append(("clf", model))
    return Pipeline(steps)

from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder


class NicheMLP(MLPClassifier):
    """Encode only the current fit's labels for sklearn 1.8 early stopping."""
    def fit(self, X, y, sample_weight=None):
        self.encoder_ = LabelEncoder()
        encoded = self.encoder_.fit_transform(y)
        return super().fit(X, encoded, sample_weight=sample_weight)

    def predict(self, X):
        return self.encoder_.inverse_transform(super().predict(X))
