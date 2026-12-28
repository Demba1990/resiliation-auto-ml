"""Figures du rapport."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from .config import FIGURES

BLEU, ORANGE, GRIS, VERT = "#1F5A7A", "#C8501E", "#8A9399", "#2E7D5B"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 13,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False})


def _sauver(fig, nom):
    fig.tight_layout()
    fig.savefig(FIGURES / nom, dpi=150)
    plt.close(fig)


def piege(d, res):
    fig, (g, r) = plt.subplots(1, 2, figsize=(12, 4.8))
    ordre = ["baisse", "stable", "hausse"]
    t = [res["effet_par_groupe"][k] for k in ordre]
    taux = [x["resiliation"] for x in t]
    et = [1.96 * np.sqrt(x["resiliation"] * (1 - x["resiliation"]) / x["contrats"]) for x in t]
    g.bar(range(3), taux, yerr=et, color=[ORANGE, GRIS, GRIS], width=0.6, capsize=4)
    g.set_xticks(range(3), [f"Malus en {k}\nprime {x['variation_moyenne']:+.0%}" if k != "stable" else
                            f"Malus stable\nprime {abs(x['variation_moyenne']):.0%}" for k, x in zip(ordre, t)])
    g.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    g.set_ylabel("Taux de résiliation")
    g.set_title("Ceux dont la prime baisse partent le plus")
    noms = list(res["effet_variation"])[:3]
    for i, n in enumerate(noms):
        e = res["effet_variation"][n]
        c = ORANGE if e["effet"] < 0 else BLEU
        r.plot([e["bas"], e["haut"]], [i, i], color=c, lw=3)
        r.plot(e["effet"], i, "o", color=c, ms=9)
        r.annotate(f"{e['effet']:+.2f}".replace(".", ","), (e["effet"], i), (0, 10), textcoords="offset points", ha="center", color=c)
    r.axvline(0, color="#444", lw=1)
    r.set_yticks(range(3), noms)
    r.set_ylim(2.5, -0.6)
    r.set_xlabel("Effet d'une hausse de prime sur la résiliation (logit, IC 95 %)")
    r.set_title("Le signe s'inverse avec le bonus-malus")
    _sauver(fig, "01_piege_bonus_malus.png")


def reponse(reponses):
    fig, ax = plt.subplots(figsize=(8.5, 5))
    styles = {"Modèle naïf (variation seule)": (ORANGE, "--"), "Régression logistique": (BLEU, "-"),
              "LightGBM contraint": (VERT, "-"), "LightGBM libre": (GRIS, "-")}
    for n, (c, s) in styles.items():
        ax.plot(reponses.index, reponses[n], s, color=c, lw=2.3, label=n)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    ax.set_xlabel("Variation uniforme du tarif")
    ax.set_ylabel("Taux de résiliation prédit")
    ax.set_title("Quatre modèles, quatre réponses au prix")
    ax.legend()
    _sauver(fig, "02_reponse_au_prix.png")


def calibration(dec):
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.bar(dec.index, dec.observe, color=GRIS, width=0.7, label="Observé")
    ax.plot(dec.index, dec.predit, "o-", color=BLEU, lw=2, label="Prédit")
    ax.set_xticks(dec.index)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("Contrats de test, du risque de départ le plus faible (1) au plus élevé (10)")
    ax.set_ylabel("Taux de résiliation")
    ax.set_title("Le score classe bien, mais surestime les plus risqués")
    ax.legend()
    _sauver(fig, "03_calibration.png")


def marge(s):
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.fill_between(s.taux, s.delta_resiliation_bas * 100, s.delta_resiliation_haut * 100, color=BLEU, alpha=0.18, label="IC 95 %")
    ax.plot(s.taux, s.delta_resiliation * 100, color=BLEU, lw=2.5, label="Estimation centrale")
    ax.axhline(0, color="#444", lw=0.8)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("Variation uniforme du tarif")
    ax.set_ylabel("Écart de résiliation (points)")
    ax.set_title("Effet estimé d'une variation de tarif sur les départs")
    ax.legend(loc="upper left")
    _sauver(fig, "04_scenarios.png")


def tout(d, res, reponses, dec, s):
    piege(d, res)
    reponse(reponses)
    calibration(dec)
    marge(s)
