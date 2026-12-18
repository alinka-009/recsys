from catboost import CatBoostClassifier


class Attractiveness:
    def __init__(self, depth=4):
        self.model = CatBoostClassifier(
            iterations=200, depth=depth, learning_rate=0.05,
            loss_function='Logloss', random_seed=42, thread_count=4,
            verbose=False, allow_writing_files=False,
        )

    def fit(self, x, y):
        self.model.fit(x, y)
        return self

    def predict(self, x):
        return self.model.predict_proba(x)[:, 1]
