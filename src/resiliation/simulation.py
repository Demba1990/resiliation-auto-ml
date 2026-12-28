"""Effet d'une variation uniforme de tarif sur les résiliations et la marge d'un an."""
import numpy as np
import pandas as pd
from scipy.optimize import brentq

from .modeles import sigmoide


def scenario(d, p0, effet, taux, valeur_future=0.0):
    """p0 : probabilité de résilier au tarif actuel ; effet : pente du logit par unité de log(prime)."""
    p0 = np.asarray(p0)
    p = sigmoide(np.log(p0 / (1 - p0)) + effet * np.log1p(taux))
    prime = d.prime.to_numpy() * (1 + taux)
    marge = (1 - p) * (prime - d.prime_technique.to_numpy() + valeur_future)
    return {"taux": taux, "resiliation": float(p.mean()), "primes": float(((1 - p) * prime).sum()), "marge": float(marge.sum())}


def courbe(d, p0, effet, taux, valeur_future=0.0):
    t = pd.DataFrame([scenario(d, p0, effet, x, valeur_future) for x in taux])
    base = scenario(d, p0, effet, 0.0, valeur_future)
    t["delta_resiliation"] = t.resiliation - base["resiliation"]
    t["delta_primes"] = t.primes / base["primes"] - 1
    t["delta_marge"] = t.marge - base["marge"]
    return t


def effet_seuil(d, p0, taux, valeur_future=0.0, borne=400.0):
    """Sensibilité à partir de laquelle la variation `taux` fait perdre de la marge ; None au-delà de `borne`."""
    def gain(b):
        return scenario(d, p0, b, taux, valeur_future)["marge"] - scenario(d, p0, b, 0.0, valeur_future)["marge"]
    return float(brentq(gain, 0, borne)) if gain(0) * gain(borne) < 0 else None
