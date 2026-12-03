from sklearn.base import BaseEstimator, TransformerMixin


class FeatureOrder(BaseEstimator, TransformerMixin):
    """Keep serving on the same named columns the model was trained with."""

    def __init__(self, columns: list[str] | None = None):
        self.columns = columns or []

    def fit(self, data, _labels=None):
        missing = [name for name in self.columns if name not in data.columns]
        if missing:
            raise ValueError(f"missing features: {missing}")
        return self

    def transform(self, data):
        return data[list(self.columns)]
