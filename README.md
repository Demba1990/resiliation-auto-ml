# Résiliation et sensibilité au prix en assurance automobile

Projet personnel sur **23 060 renouvellements automobiles réels**, issus d'une base publique (`eudirectlapse`).

La question posée : **si l'assureur augmente ses prix, combien de clients partent, et peut-on faire confiance au modèle qui le dit ?**

## L'essentiel

1. **Un modèle naïf conclut qu'augmenter les prix fidélise les clients.** C'est faux : les clients dont le malus baisse voient leur prime baisser *et* résilient davantage (16,1 % contre 10,2 % quand le malus est stable).
2. **En tenant compte du bonus-malus, le signe s'inverse.** Une hausse de prime est alors associée à plus de départs, ce qui est attendu.
3. **La précision ne révèle pas le problème.** Un LightGBM libre a la même AUC que la régression logistique, mais il prédit *moins* de départs si l'on augmente tous les prix de 5 %.

![Le piège du bonus-malus](reports/figures/01_piege_bonus_malus.png)

## Le piège : un paradoxe de Simpson

La variation de prime est presque entièrement dictée par le bonus-malus.

| Évolution du malus | Contrats | Variation moyenne de prime | Résiliation |
|---|---:|---:|---:|
| Baisse | 10 155 | −4 % | **16,1 %** |
| Stable | 12 036 | 0 % | 10,2 % |
| Hausse | 869 | +40 % | 9,8 % |

Effet d'une hausse de prime sur la résiliation (coefficient logit par unité de log-variation, IC à 95 %) :

| Variables prises en compte | Effet | IC à 95 % |
|---|---:|---|
| Variation de prime seule | **−0,78** | −1,24 à −0,33 |
| Variation + bonus-malus | **+1,38** | +0,61 à +2,16 |
| Toutes les variables | **+1,60** | +0,79 à +2,40 |

Une explication possible : un conducteur dont le malus baisse est un bon risque, que la concurrence attire plus facilement. Les données ne permettent pas de le vérifier.

## Comparaison des modèles

Réglages choisis par validation croisée à 5 plis sur 18 448 contrats, résultats mesurés sur 4 612 contrats de test.

| Modèle | AUC (CV) ↑ | AUC (test) ↑ | Log-loss (test) ↓ | Départs prédits si +5 % |
|---|---:|---:|---:|---:|
| Taux moyen | 0,500 | 0,500 | 0,3828 | 12,8 % |
| **Régression logistique (retenue)** | 0,631 | 0,622 | 0,3737 | **14,3 %** |
| LightGBM libre | 0,631 | 0,619 | 0,3733 | 11,6 % (en baisse) |
| LightGBM contraint | 0,632 | 0,620 | 0,3736 | 14,0 % |

Au tarif actuel, tous prédisent 12,8 %. L'écart d'AUC entre LightGBM et la régression n'est pas significatif (−0,003 ; IC à 95 % par bootstrap : −0,011 à 0,006).

**La régression logistique est retenue** : aussi précise, plus lisible, et elle donne une incertitude sur l'effet du prix. Le LightGBM contraint, à qui l'on interdit de baisser quand la prime monte, donne une réponse proche.

![Réponse au prix](reports/figures/02_reponse_au_prix.png)

**Une AUC de 0,62 reste modeste**, et c'est normal : l'essentiel des raisons de partir (vente du véhicule, devis concurrent, sinistre mal géré) est absent des données. Le score reste utile pour cibler : les 20 % de contrats les plus risqués regroupent 32 % des résiliations.

![Calibration](reports/figures/03_calibration.png)

## Et si l'on augmentait tous les prix de 5 % ?

| Résultat estimé | Valeur | IC à 95 % |
|---|---:|---|
| Taux de résiliation | 12,8 % → 14,2 % | 13,5 % à 14,9 % |
| Primes conservées | +3,2 % | |

L'intervalle ne porte que sur l'effet du prix.

**Faut-il en conclure qu'il suffit d'augmenter les prix ?** Non. Sur un an, le calcul dit presque toujours oui, car un client qui part ne coûte que la petite marge de l'année. La bonne question est donc : à partir de quelle sensibilité au prix la hausse ferait-elle perdre de l'argent ?

| Valeur future perdue par client parti (hypothèse) | Sensibilité seuil | Sensibilité estimée |
|---:|---:|---:|
| 0 € | 45,0 | 2,5 (1,3 à 3,7) |
| 100 € | 16,6 | 2,5 (1,3 à 3,7) |
| 200 € | 10,6 | 2,5 (1,3 à 3,7) |
| 400 € | 6,2 | 2,5 (1,3 à 3,7) |

La sensibilité estimée ici additionne les quatre variables de prix (variation, écart au marché, écart au technique, niveau de prime), qui bougent toutes quand la prime change. La marge est l'écart entre la prime et la prime technique, hors frais.

![Scénarios](reports/figures/04_scenarios.png)

## Limites

- **Une association, pas une preuve de cause à effet.** Les variations de prix n'ont pas été fixées au hasard. Contrôler le bonus-malus corrige le biais le plus visible, pas forcément tous. Pour trancher, il faudrait un test tarifaire aléatoire.
- **Peu de vraies variations de prix.** Quand le malus est stable, 93 % des primes ne bougent pas : l'effet n'y est pas mesurable (IC de −4,0 à +9,7). Il est surtout identifié chez les clients dont le malus baisse. Les simulations s'arrêtent à ±5 %.
- **Un piège repéré sur toutes les données.** Il a été découvert en explorant l'ensemble du jeu ; seuls la comparaison des modèles et leurs réglages respectent la séparation avec le test.
- **Le score surestime les contrats les plus risqués** : 25,2 % prédits contre 20,6 % observés dans le dernier dixième.
- **Une seule année, un seul assureur**, tous deux inconnus : pas de validation dans le temps, pas de réaction des concurrents.
- **Le sexe est dans la base mais n'est pas utilisé** : son usage tarifaire est interdit dans l'Union européenne.
- **Utiliser la sensibilité au prix pour faire payer plus cher les clients fidèles pose une question d'équité.** Ici, seules des hausses uniformes sont simulées.

## Lancer le projet

Python 3.10 à 3.12. Sous Windows, double-cliquez sur `Lancer le simulateur.bat`.

```bash
git clone https://github.com/Demba1990/resiliation-auto-ml.git
cd resiliation-auto-ml
pip install -r requirements.txt
pip install -e .

streamlit run app/streamlit_app.py    # simulateur, avec le modèle déjà estimé
python -m resiliation.entrainer       # télécharge les données et refait tout (environ 1 min)
pytest                                # 12 tests
```

## Organisation

```
src/resiliation/
  config.py        chemins et hypothèses
  donnees.py       téléchargement vérifié, nettoyage, variables de prix
  modeles.py       régression logistique avec erreurs robustes, LightGBM
  evaluation.py    AUC, calibration, bootstrap
  simulation.py    scénarios de prix et sensibilité seuil
  graphiques.py    figures du rapport
  entrainer.py     chaîne complète
app/               simulateur Streamlit
tests/             tests sur un portefeuille simulé où le piège est construit exprès
reports/           résultats chiffrés, coefficients, figures
```

## Source des données

`eudirectlapse`, paquet R [CASdatasets](https://github.com/dutangc/CASdatasets) (C. Dutang, A. Charpentier). Les données ne sont pas redistribuées dans ce dépôt.
