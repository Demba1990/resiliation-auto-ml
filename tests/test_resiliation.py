"""Tests sur un portefeuille simulé dont les effets sont connus."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from resiliation.config import MODELE, RAPPORTS
from resiliation.donnees import CATEGORIES, PRIX, appliquer_hausse, preparer
from resiliation.evaluation import bootstrap_ecart_auc, deciles, mesures, part_captee
from resiliation.modeles import Boosting, Logit, sigmoide
from resiliation.simulation import courbe, effet_seuil, scenario

RACINE = Path(__file__).resolve().parents[1]
EFFET = 3.0


@pytest.fixture(scope="module")
def d():
    """Vrai effet du prix positif (+3), masqué par le malus : ceux dont le malus baisse partent plus."""
    rng, n = np.random.default_rng(1), 20000
    bm = rng.choice(["down", "stable", "up"], n, p=[0.45, 0.45, 0.10])
    h = np.select([bm == "down", bm == "stable"], [-0.08, 0.0], 0.25) + rng.normal(0, 0.05, n)
    last = rng.uniform(200, 600, n)
    final = last * np.exp(h)
    z = -2.0 + EFFET * h - 1.2 * (bm == "stable") - 2.0 * (bm == "up")
    brut = pd.DataFrame({
        "lapse": rng.random(n) < sigmoide(z), "polholder_age": rng.integers(19, 80, n), "polholder_BMCevol": bm,
        "polholder_diffdriver": rng.choice(["same", "only partner", "young drivers", "commercial"], n),
        "polholder_gender": "Male", "polholder_job": rng.choice(["medical", "normal"], n), "policy_age": rng.integers(0, 15, n),
        "policy_caruse": rng.choice(["private or freelance work", "unknown"], n), "policy_nbcontract": rng.integers(1, 9, n),
        "prem_final": final, "prem_freqperyear": rng.choice(["1 per year", "2 per year", "4 per year", "12 per year"], n),
        "prem_last": last, "prem_market": last * np.exp(rng.normal(0, 0.2, n)), "prem_pure": last * 0.95,
        "vehicl_age": rng.integers(0, 18, n), "vehicl_agepurchase": rng.integers(0, 18, n),
        "vehicl_garage": rng.choice(["street", "carport"], n), "vehicl_powerkw": rng.choice(["75 kW", "125-300 kW"], n),
        "vehicl_region": rng.choice(["Reg1", "Reg2"], n)})
    return preparer(brut)


def test_preparation(d):
    assert not d.isna().any().any()
    assert set(d.bonus_malus) == {"baisse", "stable", "hausse"}
    assert d.nb_contrats.max() == 5 and set(d.puissance) == {75.0, 125.0}
    assert not any("sexe" in c or "gender" in c for c in d.columns)


def test_modalite_inconnue_refusee(d):
    with pytest.raises((ValueError, AttributeError)):
        preparer(pd.DataFrame({"lapse": [1]}))


def test_hausse_change_seulement_la_prime(d):
    e = appliquer_hausse(d, 0.05)
    for v in PRIX:
        assert np.allclose(e[v] - d[v], np.log(1.05))
    assert e.prime_precedente.equals(d.prime_precedente) and e.bonus_malus.equals(d.bonus_malus)


def test_logit_identique_a_scikit_learn(d):
    m = Logit(["variation", "log_prime"], ["bonus_malus"]).fit(d, d.resilie)
    X = m._matrice(d).drop(columns="constante")
    ref = LogisticRegression(C=1e10, max_iter=2000, tol=1e-10).fit(X, d.resilie)
    assert np.allclose(m.coef_.drop("constante"), ref.coef_[0], atol=0.02)


def test_le_piege_est_detecte(d):
    naif = Logit(["variation"], []).fit(d, d.resilie).combinaison(["variation"])
    corrige = Logit(["variation"], ["bonus_malus"]).fit(d, d.resilie).combinaison(["variation"])
    assert naif["haut"] < 0
    assert corrige["bas"] < EFFET < corrige["haut"]


def test_boosting_contraint_jamais_decroissant(d):
    m = Boosting(True, n_estimators=60).fit(d, d.resilie)
    p = [m.predire(appliquer_hausse(d.head(1000), x)) for x in (0, 0.02, 0.05, 0.10)]
    assert all((b >= a - 1e-12).all() for a, b in zip(p, p[1:]))


def test_mesures():
    y, p = np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])
    assert mesures(y, p)["auc"] == 1
    assert part_captee(y, p, 0.5) == 1
    assert mesures(y, np.full(4, 0.5))["auc"] == 0.5


def test_bootstrap_nul_si_modeles_identiques(d):
    p = np.random.default_rng(0).random(len(d))
    assert bootstrap_ecart_auc(d.resilie, p, p, 20) == {"ecart": 0, "bas": 0, "haut": 0}
    assert deciles(d.resilie, p).contrats.sum() == len(d)


def test_simulation(d):
    p0 = np.full(len(d), 0.12)
    s = scenario(d, p0, 2.5, 0.0)
    assert s["resiliation"] == pytest.approx(0.12)
    assert s["marge"] == pytest.approx(0.88 * (d.prime - d.prime_technique).sum())
    c = courbe(d, p0, 2.5, [-0.05, 0, 0.05])
    assert c.resiliation.is_monotonic_increasing and c.delta_marge[1] == 0


def test_seuil_annule_le_gain_et_baisse_avec_la_valeur_du_client(d):
    p0 = np.full(len(d), 0.12)
    s = [effet_seuil(d, p0, 0.05, v) for v in (100, 200, 400)]
    assert s[0] > s[1] > s[2] > 0
    gain = scenario(d, p0, s[0], 0.05, 100)["marge"] - scenario(d, p0, s[0], 0, 100)["marge"]
    assert abs(gain) < 1


@pytest.mark.skipif(not MODELE.exists(), reason="modèle non entraîné")
def test_simulateur():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(RACINE / "app" / "streamlit_app.py"), default_timeout=60).run()
    assert not at.exception and len(at.metric) == 3
    risque = []
    for x in (-5, 0, 5):
        at.slider[0].set_value(x).run()
        assert not at.exception
        risque.append(float(at.metric[1].value.replace(" %", "").replace(",", ".")))
    assert risque[0] < risque[1] < risque[2]


def test_rapport_coherent():
    r = json.loads((RAPPORTS / "resultats.json").read_text("utf-8"))
    assert r["contrats"] == r["apprentissage"] + r["test"] == 23060
    assert r["effet_variation"]["Variation seule"]["haut"] < 0 < r["effet_variation"]["Variation + bonus-malus"]["bas"]
    assert set(CATEGORIES) <= {k.split("=")[0] for k in pd.read_csv(RAPPORTS / "coefficients.csv").variable}
