"""Chemins et hypothèses du projet."""
from pathlib import Path

RACINE = Path(__file__).resolve().parents[2]
DONNEES = RACINE / "data" / "raw" / "eudirectlapse.rda"
RAPPORTS = RACINE / "reports"
FIGURES = RAPPORTS / "figures"
MODELE = RACINE / "models" / "modele.joblib"

URL = "https://raw.githubusercontent.com/dutangc/CASdatasets/master/data/eudirectlapse.rda"
SHA256 = "d1dad3711f5d9aef01eb40aadab76f465815bc4b117cebe163bb716e919d735d"

GRAINE = 2026
PART_TEST = 0.20
PLIS = 5
HAUSSE_MAX = 0.05  # sans malus, presque aucune hausse observée ne dépasse 5 %
VALEURS_FUTURES = (0, 100, 200, 400)  # euros perdus en plus de la marge de l'année quand un client part (hypothèses)
