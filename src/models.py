import numpy as np
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


class Rule:
    """Aim features mein se train fold par sab se behtar single-feature threshold rule."""
    CANDS = ["aim_speed_max", "aim_acc_absmax", "snap_ratio",
             "head_dist_drop", "head_dist_last", "aim_speed_mean"]
    def __init__(self, seed=0): pass
    def fit(self, X, y, Xva=None, yva=None):
        from sklearn.metrics import roc_auc_score
        aucs = {c: roc_auc_score(y, X[c]) for c in self.CANDS}
        self.c = max(aucs, key=lambda c: abs(aucs[c] - 0.5))
        self.sign = 1.0 if aucs[self.c] >= 0.5 else -1.0
        return self
    def score(self, X):
        return self.sign * X[self.c].to_numpy()


class RF:
    def __init__(self, seed=0):
        self.m = RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                        class_weight="balanced_subsample",
                                        n_jobs=-1, random_state=seed)
    def fit(self, X, y, Xva=None, yva=None):
        self.m.fit(X, y); return self
    def score(self, X):
        return self.m.predict_proba(X)[:, 1]


class XGB:
    def __init__(self, seed=0): self.seed = seed
    def fit(self, X, y, Xva, yva):
        spw = (y == 0).sum() / (y == 1).sum()
        self.m = xgb.XGBClassifier(
            n_estimators=2000, max_depth=5, learning_rate=0.03, subsample=0.8,
            colsample_bytree=0.7, min_child_weight=3, reg_lambda=3.0,
            scale_pos_weight=spw, tree_method="hist", eval_metric="aucpr",
            early_stopping_rounds=50, random_state=self.seed, n_jobs=-1)
        self.m.fit(X, y, eval_set=[(Xva, yva)], verbose=False)
        return self
    def score(self, X):
        return self.m.predict_proba(X)[:, 1]


class SVM:
    """RBF SVM, 90k par slow hai, is liye train subsample (max 20k)."""
    def __init__(self, seed=0, sub=20000):
        self.seed, self.sub = seed, sub
        self.m = make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced"))
    def fit(self, X, y, Xva=None, yva=None):
        if len(X) > self.sub:
            i = np.random.default_rng(self.seed).choice(len(X), self.sub, replace=False)
            X, y = X.iloc[i], y[i]
        self.m.fit(X, y); return self
    def score(self, X):
        return self.m.decision_function(X)


MODELS = {"rule": Rule, "rf": RF, "xgb": XGB, "svm": SVM}