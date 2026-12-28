"""Chaîne complète : python -m resiliation.entrainer"""
import json

import joblib
import numpy as np
import pandas as pd

from . import graphiques
from .config import FIGURES, HAUSSE_MAX, MODELE, RAPPORTS, VALEURS_FUTURES
from .donnees import CATEGORIES, NUMERIQUES, PRIX, appliquer_hausse, charger, decouper
from .evaluation import bootstrap_ecart_auc, deciles, mesures, part_captee, validation_croisee
from .modeles import GRILLE, Boosting, Logit
from .simulation import courbe, effet_seuil


class Constante:
    def fit(self, d, y):
        self.p = float(np.mean(y))
        return self

    def predire(self, d):
        return np.full(len(d), self.p)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    MODELE.parent.mkdir(parents=True, exist_ok=True)
    d = charger()
    app, test = decouper(d)
    res = {"contrats": len(d), "apprentissage": len(app), "test": len(test), "taux_resiliation": float(d.resilie.mean())}

    # 1. Le piège : effet de la variation de prime, sans puis avec le bonus-malus
    effets = {
        "Variation seule": Logit(["variation"], []),
        "Variation + bonus-malus": Logit(["variation"], ["bonus_malus"]),
        "Toutes les variables": Logit(),
        "Toutes sauf bonus-malus": Logit(categories=[c for c in CATEGORIES if c != "bonus_malus"]),
    }
    res["effet_variation"] = {n: m.fit(d, d.resilie).combinaison(["variation"]) for n, m in effets.items()}
    res["effet_par_groupe"] = {}
    for g, k in d.groupby("bonus_malus"):
        # contrôles réduits : sur un petit groupe, les modalités rares n'ont parfois aucune résiliation
        m = Logit(categories=["tranche_age", "anciennete", "paiement"]).fit(k, k.resilie)
        res["effet_par_groupe"][g] = {"contrats": len(k), "resiliation": float(k.resilie.mean()),
                                      "variation_moyenne": float(np.expm1(k.variation).mean()), **m.combinaison(["variation"])}

    # 2. Modèles : réglages choisis par validation croisée sur l'apprentissage seul
    choix = {}
    for monotone in (False, True):
        essais = [(validation_croisee(lambda r=r: Boosting(monotone, **r), app), r) for r in GRILLE]
        choix[monotone] = min(essais, key=lambda e: e[0]["log_loss"])[1]
    fabriques = {
        "Taux moyen": Constante, "Régression logistique": Logit,
        "LightGBM libre": lambda: Boosting(False, **choix[False]),
        "LightGBM contraint": lambda: Boosting(True, **choix[True]),
    }
    res["reglages"] = {"libre": choix[False], "contraint": choix[True]}
    res["modeles"], pred, ajustes = {}, {}, {}
    for nom, f in fabriques.items():
        cv = validation_croisee(f, app)
        ajustes[nom] = f().fit(app, app.resilie)
        pred[nom] = ajustes[nom].predire(test)
        res["modeles"][nom] = {"cv_auc": cv["auc"], "cv_log_loss": cv["log_loss"], **mesures(test.resilie, pred[nom]),
                               "part_captee_20": part_captee(test.resilie, pred[nom])}
    y = test.resilie
    res["ecart_auc_vs_logit"] = {n: bootstrap_ecart_auc(y, pred["Régression logistique"], pred[n])
                                 for n in ("LightGBM libre", "LightGBM contraint")}

    # 3. Que prédit chaque modèle si toute la grille bouge ? (contrats de test)
    grille = np.round(np.linspace(-HAUSSE_MAX, HAUSSE_MAX, 11), 3)
    lignes = {n: [float(ajustes[n].predire(appliquer_hausse(test, x)).mean()) for x in grille]
              for n in ("Régression logistique", "LightGBM libre", "LightGBM contraint")}
    naif = Logit(["variation"], []).fit(app, app.resilie)
    lignes["Modèle naïf (variation seule)"] = [float(naif.predire(appliquer_hausse(test, x)).mean()) for x in grille]
    reponses = pd.DataFrame(lignes, index=pd.Index(grille, name="variation_tarif"))
    reponses.to_csv(RAPPORTS / "reponse_au_prix.csv", float_format="%.5f")

    # 4. Simulation du portefeuille entier, avec la régression logistique et son incertitude
    final = Logit().fit(d, d.resilie)
    p0, effet = final.predire(d), final.combinaison(PRIX)
    res["effet_total_prime"] = effet
    sim = {n: courbe(d, p0, effet[n], grille) for n in ("bas", "effet", "haut")}
    sortie = sim["effet"].copy()
    for n in ("bas", "haut"):
        sortie[f"delta_resiliation_{n}"], sortie[f"delta_marge_{n}"] = sim[n].delta_resiliation, sim[n].delta_marge
    sortie.to_csv(RAPPORTS / "scenarios.csv", index=False, float_format="%.5f")
    res["scenario_plus_5"] = {k: float(v) for k, v in sortie.iloc[-1].items()}
    res["effet_seuil_plus_5"] = {str(v): effet_seuil(d, p0, HAUSSE_MAX, v) for v in VALEURS_FUTURES}

    final.table().to_csv(RAPPORTS / "coefficients.csv", float_format="%.4f", index_label="variable")
    dec = deciles(y, pred["Régression logistique"])
    dec.to_csv(RAPPORTS / "deciles.csv", float_format="%.4f")
    joblib.dump({"modele": final, "effet": effet, "reference": d[NUMERIQUES].median().to_dict(),
                 "modalites": final.modalites_}, MODELE, compress=3)
    (RAPPORTS / "resultats.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), "utf-8")
    graphiques.tout(d, res, reponses, dec, sortie)
    return res


if __name__ == "__main__":
    print(json.dumps(main(), ensure_ascii=False, indent=2))
