"""Simulateur : streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from resiliation.config import HAUSSE_MAX, MODELE  # noqa: E402
from resiliation.donnees import variables_prix  # noqa: E402
from resiliation.simulation import scenario  # noqa: E402

st.set_page_config(page_title="Résiliation et prix", layout="centered")


@st.cache_resource
def charger_modele():
    return joblib.load(MODELE)


m = charger_modele()
ordre = {"tranche_age": ["25 et moins", "26-30", "31-35", "36-40", "41-50", "51-60", "61 et plus"],
         "anciennete": ["0", "1", "2", "3-4", "5-8", "9 et plus"],
         "paiement": ["annuel", "semestriel", "trimestriel", "mensuel"], "bonus_malus": ["baisse", "stable", "hausse"]}


def eur(x):
    return f"{x:,.0f} €".replace(",", " ")


def pct(x):
    return f"{x:.1%}".replace(".", ",").replace("%", " %")


st.title("Et si la prime augmentait\u00a0?")
st.caption("Projet personnel sur 23 060 renouvellements automobiles publics. Outil de démonstration, pas un tarif réel.")

g, dr = st.columns(2)
choix = {v: mod[0] for v, mod in m["modalites"].items()}
choix["tranche_age"] = g.selectbox("Âge de l'assuré", ordre["tranche_age"], index=3)
choix["anciennete"] = g.selectbox("Ancienneté du contrat (années)", ordre["anciennete"], index=1)
choix["bonus_malus"] = g.selectbox("Évolution du malus", ordre["bonus_malus"], index=1)
choix["paiement"] = g.selectbox("Paiement", ordre["paiement"])
prime = dr.number_input("Prime de renouvellement (€)", 100, 1500, 320, 10)
marche = dr.number_input("Prime du marché (€)", 100, 1500, 320, 10)
technique = dr.number_input("Prime technique (€)", 100, 1500, 300, 10)
variation = {"baisse": -0.02, "stable": 0.0, "hausse": 0.36}[choix["bonus_malus"]]
taux = st.slider("Variation de la prime (%)", -int(HAUSSE_MAX * 100), int(HAUSSE_MAX * 100), 3) / 100

client = variables_prix(pd.DataFrame([{**choix, **m["reference"], "prime": float(prime), "prime_precedente": prime / (1 + variation),
                                       "prime_marche": float(marche), "prime_technique": float(technique)}]))
p0 = m["modele"].predire(client)
avant, apres = scenario(client, p0, m["effet"]["effet"], 0), scenario(client, p0, m["effet"]["effet"], taux)
bas, haut = sorted(scenario(client, p0, m["effet"][k], taux)["resiliation"] for k in ("bas", "haut"))

a, b, c = st.columns(3)
a.metric("Prime proposée", eur(prime * (1 + taux)), f"{taux:+.0%}".replace("%", " %"), delta_color="off")
b.metric("Risque de résiliation", pct(apres["resiliation"]),
         f"{(apres['resiliation'] - avant['resiliation']) * 100:+.1f} point".replace(".", ","), delta_color="inverse")
c.metric("Marge attendue sur l'année", eur(apres["marge"]), f"{apres['marge'] - avant['marge']:+.0f} €")
st.write(f"Effet du prix incertain : le risque serait entre **{pct(bas)}** et **{pct(haut)}** (intervalle à 95 % sur cet effet seul).")

axe = np.linspace(-HAUSSE_MAX, HAUSSE_MAX, 21)
st.line_chart(pd.DataFrame({"Risque de résiliation (%)": [scenario(client, p0, m["effet"]["effet"], x)["resiliation"] * 100 for x in axe]},
                           index=pd.Index(np.round(axe * 100, 1), name="Variation de la prime (%)")),
              x_label="Variation de la prime (%)", y_label="Risque de résiliation (%)")
st.info("Les hausses passées n'ont pas été fixées au hasard : ces résultats montrent une association, pas une preuve de cause à effet. "
        "La marge ne compte ni les frais, ni la valeur future du client.")
