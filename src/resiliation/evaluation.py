"""Mesures de qualité, validation croisée et bootstrap."""
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .config import GRAINE, PLIS


def mesures(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return {"auc": float(roc_auc_score(y, p)) if np.ptp(p) > 0 else 0.5, "log_loss": float(log_loss(y, p)),
            "brier": float(brier_score_loss(y, p)), "reel_sur_predit": float(y.sum() / p.sum())}


def validation_croisee(fabrique, d):
    scores = []
    for a, v in StratifiedKFold(PLIS, shuffle=True, random_state=GRAINE).split(d, d.resilie):
        app, val = d.iloc[a], d.iloc[v]
        scores.append(mesures(val.resilie, fabrique().fit(app, app.resilie).predire(val)))
    return pd.DataFrame(scores)[["auc", "log_loss"]].mean().to_dict()


def bootstrap_ecart_auc(y, p_a, p_b, n=500):
    """Écart d'AUC (b - a) sur les mêmes contrats rééchantillonnés, intervalle à 95 %."""
    y, p_a, p_b = map(np.asarray, (y, p_a, p_b))
    rng, ecarts = np.random.default_rng(GRAINE), []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        ecarts.append(roc_auc_score(y[i], p_b[i]) - roc_auc_score(y[i], p_a[i]))
    return {"ecart": float(roc_auc_score(y, p_b) - roc_auc_score(y, p_a)),
            "bas": float(np.quantile(ecarts, 0.025)), "haut": float(np.quantile(ecarts, 0.975))}


def deciles(y, p, n=10):
    t = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    t["groupe"] = pd.qcut(t.p.rank(method="first"), n, labels=False) + 1
    return t.groupby("groupe").agg(contrats=("y", "size"), predit=("p", "mean"), observe=("y", "mean"))


def part_captee(y, p, part=0.20):
    """Part des résiliations contenue dans les contrats au score le plus élevé."""
    y, p = np.asarray(y), np.asarray(p)
    k = int(round(len(y) * part))
    return float(y[np.argsort(-p, kind="stable")[:k]].sum() / y.sum())
