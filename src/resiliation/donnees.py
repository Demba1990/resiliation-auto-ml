"""Téléchargement vérifié, nettoyage et variables."""
import hashlib
import urllib.request

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import DONNEES, GRAINE, PART_TEST, SHA256, URL

PRIX = ["variation", "ecart_marche", "ecart_technique", "log_prime"]
NUMERIQUES = ["age_vehicule", "age_achat", "nb_contrats", "puissance"]
CATEGORIES = ["bonus_malus", "tranche_age", "anciennete", "paiement", "conducteurs", "metier", "usage", "garage", "region"]


def telecharger():
    if not DONNEES.exists():
        DONNEES.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=60) as r:
            DONNEES.write_bytes(r.read())
    if hashlib.sha256(DONNEES.read_bytes()).hexdigest() != SHA256:
        raise ValueError(f"{DONNEES} ne correspond pas à la version attendue : supprimez-le et relancez.")
    return DONNEES


def charger():
    import rdata  # utile seulement pour lire le fichier R

    return preparer(rdata.read_rda(telecharger())["eudirectlapse"])


def variables_prix(d):
    """Les quatre variables de prix dépendent toutes de la prime proposée : elles bougent ensemble."""
    d = d.copy()
    d["variation"] = np.log(d.prime / d.prime_precedente)
    d["ecart_marche"] = np.log(d.prime / d.prime_marche)
    d["ecart_technique"] = np.log(d.prime / d.prime_technique)
    d["log_prime"] = np.log(d.prime)
    return d


def preparer(brut):
    b = brut
    puissance = b.vehicl_powerkw.astype(str).str.extract(r"^(\d+)")[0].astype(float)
    d = pd.DataFrame({
        "resilie": b.lapse.astype(int),
        "prime": b.prem_final.astype(float),
        "prime_precedente": b.prem_last.astype(float),
        "prime_marche": b.prem_market.astype(float),
        "prime_technique": b.prem_pure.astype(float),
        "age_vehicule": b.vehicl_age.astype(float),
        "age_achat": b.vehicl_agepurchase.astype(float),
        "nb_contrats": b.policy_nbcontract.astype(float).clip(upper=5),
        "puissance": puissance,
        "bonus_malus": b.polholder_BMCevol.astype(str).map({"down": "baisse", "stable": "stable", "up": "hausse"}),
        "tranche_age": pd.cut(b.polholder_age.astype(int), [0, 25, 30, 35, 40, 50, 60, 120],
                              labels=["25 et moins", "26-30", "31-35", "36-40", "41-50", "51-60", "61 et plus"]).astype(str),
        "anciennete": pd.cut(b.policy_age.astype(int), [-1, 0, 1, 2, 4, 8, 99],
                             labels=["0", "1", "2", "3-4", "5-8", "9 et plus"]).astype(str),
        "paiement": b.prem_freqperyear.astype(str).map({"1 per year": "annuel", "2 per year": "semestriel",
                                                        "4 per year": "trimestriel", "12 per year": "mensuel"}),
        # les modalités de moins de 50 contrats sont regroupées
        "conducteurs": b.polholder_diffdriver.astype(str).map({
            "same": "assuré seul", "only partner": "conjoint", "all drivers > 24": "tous plus de 24 ans",
            "young drivers": "jeune conducteur", "learner 17": "jeune conducteur"}).fillna("autre"),
        "metier": b.polholder_job.astype(str).map({"medical": "médical", "normal": "autre"}),
        "usage": np.where(b.policy_caruse.astype(str).str.startswith("private"), "privé", "autre ou inconnu"),
        "garage": b.vehicl_garage.astype(str),
        "region": b.vehicl_region.astype(str),
    })
    # Le sexe est dans la base mais n'est volontairement pas repris : son usage tarifaire est interdit dans l'UE.
    if d.isna().any().any():
        raise ValueError(f"Valeurs manquantes ou inconnues : {d.columns[d.isna().any()].tolist()}")
    return variables_prix(d)


def decouper(d):
    return train_test_split(d, test_size=PART_TEST, stratify=d.resilie, random_state=GRAINE)


def appliquer_hausse(d, taux):
    """Mêmes contrats, prime proposée multipliée par (1 + taux) ; marché, technique et ancienne prime inchangés."""
    d = d.copy()
    d["prime"] = d.prime * (1 + taux)
    return variables_prix(d)
