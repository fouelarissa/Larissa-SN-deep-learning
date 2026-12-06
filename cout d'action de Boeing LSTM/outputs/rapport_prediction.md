# Rapport de prédiction — Boeing (BA), 20 prochaines séances

- **Dernière séance connue :** 2026-12-04, clôture à 169.49 USD.
- **Architecture :** LSTM empilé 32 puis 16 unités, fenêtre de 60 séances, 13 variables causales, pooling par attention, tête directe de 20 rendements log cumulés, ensemble de trois graines.
- **Facteur de shrinkage appliqué :** 1.00, choisi sur la validation du modèle candidat (grille 0 à 1 par pas de 0,05).
- **Performance du protocole sur le test tenu à l'écart (2024-2026) :** RMSE de 13.71 USD sur l'ensemble des horizons, gain de -1.96 % par rapport au baseline plat, gain à j+20 de -4.13 %, précision du sens de 53.7 %.
- **Réponse centrale à j+20 :** 178.56 USD, soit +5.35 % par rapport à la dernière clôture connue.
- **Intervalle empirique à 80 % à j+20 :** de 158.26 USD à 206.53 USD, soit une largeur de 48.27 USD construite à partir des erreurs du test candidat, pas d'une loi supposée.
- **Dates données pour les séances prévues :** jours ouvrés hors jours fériés fédéraux américains ; le calendrier exact dépend des jours d'ouverture du NYSE.
- **Limite principale :** les métriques décrivent le protocole évalué sur train, validation et test séparés. Le modèle livré est ensuite réentraîné sur toute la fenêtre 2016-2026 avec une validation interne, ce qui l'adapte au régime récent sans qu'aucune métrique ne puisse décrire ses poids exacts avant l'avenir.
- **Aucun usage en négociation automatique ne devrait être tiré de ce seul travail :** les coûts de transaction, le slippage et le risque d'événement ne sont pas modélisés, et un choc nouveau rend la trajectoire centrale caduque le jour où il se produit.

Le détail séance par séance se trouve dans `outputs/prediction_20_jours.csv`.
