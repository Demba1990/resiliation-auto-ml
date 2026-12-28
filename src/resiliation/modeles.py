"""Régression logistique avec erreurs standards robustes, et LightGBM."""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from .config import GRAINE
from .donnees import CATEGORIES, NUMERIQUES, PRIX


def sigmoide(z):
    return 1 / (1 + np.exp(-np.clip(z, -35, 35)))


class Logit:
    """Moindres carrés repondérés, sans pénalisation ; variance robuste (sandwich)."""

    def __init__(self, numeriques=None, categories=None):
        self.numeriques = PRIX + NUMERIQUES if numeriques is None else numeriques
        self.categories = CATEGORIES if categories is None else categories

    def _matrice(self, d):
        X = {"constante": np.ones(len(d))}
        for v in self.numeriques:
            X[v] = d[v].to_numpy(float) - self.centres_[v]
        for v in self.categories:
            for m in self.modalites_[v][1:]:
                X[f"{v}={m}"] = (d[v] == m).to_numpy(float)
        return pd.DataFrame(X)

    def fit(self, d, y):
        self.centres_ = {v: float(d[v].mean()) for v in self.numeriques}
        # référence : la modalité la plus fréquente
        self.modalites_ = {v: d[v].value_counts().index.tolist() for v in self.categories}
        M = self._matrice(d)
        X, y, b = M.to_numpy(), np.asarray(y, float), np.zeros(M.shape[1])
        for _ in range(50):
            q = sigmoide(X @ b)
            H = X.T @ (X * (q * (1 - q))[:, None])
            pas = np.linalg.solve(H, X.T @ (y - q))
            b += pas
            if np.abs(pas).max() < 1e-9:
                break
        else:
            raise RuntimeError("La régression logistique ne converge pas.")
        inv = np.linalg.inv(H)
        U = X * (y - sigmoide(X @ b))[:, None]
        self.coef_ = pd.Series(b, index=M.columns)
        self.cov_ = pd.DataFrame(inv @ (U.T @ U) @ inv, index=M.columns, columns=M.columns)
        return self

    def predire(self, d):
        return sigmoide(self._matrice(d).to_numpy() @ self.coef_.to_numpy())

    def combinaison(self, variables):
        """Somme de coefficients avec intervalle de confiance à 95 %."""
        b = float(self.coef_[variables].sum())
        et = float(np.sqrt(self.cov_.loc[variables, variables].to_numpy().sum()))
        return {"effet": b, "bas": b - 1.96 * et, "haut": b + 1.96 * et}

    def table(self):
        et = np.sqrt(np.diag(self.cov_))
        return pd.DataFrame({"coefficient": self.coef_, "erreur_standard": et, "odds_ratio": np.exp(self.coef_),
                             "or_bas": np.exp(self.coef_ - 1.96 * et), "or_haut": np.exp(self.coef_ + 1.96 * et)})


class Boosting:
    """LightGBM ; `monotone` impose que la probabilité de résilier ne baisse jamais quand la prime monte."""

    def __init__(self, monotone=False, **reglages):
        self.monotone, self.reglages = monotone, reglages
        self.colonnes = PRIX + NUMERIQUES + CATEGORIES

    def _table(self, d):
        X = d[self.colonnes].copy()
        for v in CATEGORIES:
            X[v] = pd.Categorical(X[v], categories=self.modalites_[v])
        return X

    def fit(self, d, y):
        self.modalites_ = {v: sorted(d[v].unique()) for v in CATEGORIES}
        base = dict(n_estimators=200, learning_rate=0.03, num_leaves=8, min_child_samples=100, reg_lambda=10,
                    subsample=0.8, subsample_freq=1, colsample_bytree=0.7)
        base.update(self.reglages)
        if self.monotone:
            base["monotone_constraints"] = [int(c in PRIX) for c in self.colonnes]
        self.modele_ = LGBMClassifier(**base, random_state=GRAINE, n_jobs=4, deterministic=True, force_row_wise=True, verbose=-1)
        self.modele_.fit(self._table(d), y)
        return self

    def predire(self, d):
        return self.modele_.predict_proba(self._table(d))[:, 1]


GRILLE = [dict(num_leaves=f, n_estimators=n) for f in (4, 8, 16) for n in (150, 300, 500)]
