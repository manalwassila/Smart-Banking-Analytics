# Smart Banking Analytics — plateforme locale de démonstration

## Architecture

La plateforme ajoute une interface HTML/CSS/JavaScript sans dépendance front-end et un serveur HTTP Python de bibliothèque standard (`src/web/app.py`). Elle réutilise les fichiers CSV et artefacts existants, sans modifier les données brutes, les modèles ni PostgreSQL. Le serveur écoute exclusivement sur `127.0.0.1:8000`.

Flux d'une analyse : navigateur → `POST /api/analyze` → validation stricte des 12 features → inférence par les trois artefacts optimisés → service `CreditRiskService` et modèle final Logistic Regression calibré → calculs d'accessibilité et SHAP → résultat en mémoire, retourné au navigateur. Les scénarios utilisent le même parcours. Aucune inférence ne réentraîne les modèles.

## Variables utilisées

Seules les 12 colonnes attendues dans `models/week5/final_model.joblib` sont envoyées au scoring : `CREDIT_TYPE`, `AMOUNT_REQUESTED_MAD`, `CREDIT_TERM_MONTHS`, `MONTHLY_INCOME_MAD`, `MONTHLY_EXPENSES_MAD`, `EXISTING_DEBT_MAD`, `OTHER_MONTHLY_PAYMENTS_MAD`, `SAVINGS_MAD`, `AVG_ACCOUNT_BALANCE_MAD`, `INCOME_SOURCE`, `MONTHLY_FAMILY_EXPENSES_MAD`, `ADDITIONAL_MONTHLY_INCOME_MAD`. Les identifiants, TARGET, dates, caractéristiques démographiques, taux saisi et emploi ne sont pas des features. TARGET/TARGET_LABEL sont supprimés côté API de recherche.

Les probabilités de Logistic Regression, Random Forest et XGBoost viennent de leurs pipelines optimisés sauvegardés et calibrateurs persistés. La probabilité et la classe finales, le niveau de risque et SHAP proviennent de `models/week5/final_model.joblib` et `src/ml/prediction_service.py`. Le seuil est celui de l'artefact. La vue de performances affiche les métriques versionnées des rapports existants avec leurs partitions déclarées; elle avertit que le test semaine 5 ne concerne que le modèle final et avait été consulté en semaine 4.

## Méthodologie financière

Le revenu disponible utilise `revenu mensuel + revenu mensuel additionnel - dépenses mensuelles - paiements mensuels existants`. Le champ `EXISTING_DEBT_MAD` (encours de dette de périodicité inconnue) et les charges familiales sont montrés séparément pour ne pas interpréter l'encours comme une mensualité ou compter deux fois des charges. Un solde moyen négatif est autorisé, car il représente un découvert présent dans le dataset et dans les entrées valides du modèle.

Le DTI courant est `OTHER_MONTHLY_PAYMENTS_MAD / revenu mensuel utilisé`; le nouveau prêt est un amortissement à mensualités constantes, au taux nominal annuel divisé par 12, sans frais ni assurance. Le montant maximal est calculé en actualisant la capacité mensuelle, bornée par le revenu disponible et le plafond DTI de démonstration. Le formulaire permet de régler le plafond DTI (35 % par défaut); le seuil de revue humaine à 30 % de risque reste défini dans `DemoPolicy`. Ce sont des hypothèses de démonstration, non des règles réglementaires ou bancaires.

La sortie est une proposition `FINANCEMENT_COMPLET_A_ETUDIER`, `FINANCEMENT_PARTIEL_A_ETUDIER` ou `REVUE_HUMAINE`. Elle n'accepte ni ne refuse un crédit. Les calculs sont une aide pédagogique et doivent être validés par un professionnel.

## Pages de l'application

1. Vue générale : agrégats du dataset et scénarios synthétiques historiques.
2. Clients : recherche, attributs descriptifs, sans cible de défaut.
3. Demande : profil de scoring et contexte financier.
4. Prédictions : scores individuels et comparaison de performances documentées.
5. Aide à la décision : jauge, capacité et mensualités.
6. IA explicable : explication SHAP locale et importance globale issue du rapport réel.
7. Calculs financiers : formules, valeurs et hypothèses.
8. What-if : modifie des features et relance les trois modèles et SHAP.
9. Rapports : fiches conservées en mémoire et, si la connexion PostgreSQL et la migration additive sont disponibles, dans `public.web_analysis_history`; impression navigateur vers PDF.

## Démarrage sous Windows

À la racine du dépôt :

```powershell
.\.venv\Scripts\Activate.ps1
python -m src.web.app
```

Ouvrir `http://127.0.0.1:8000`. Pour fermer le serveur, `Ctrl+C`. Le port peut être changé dans les deux constantes `host, port` de `src/web/app.py`.

## API locale

- `GET /api/health`
- `GET /api/dashboard`
- `GET /api/models`
- `GET /api/options`
- `GET /api/clients?q=...` (25 lignes maximum)
- `GET /api/shap/global`
- `GET /api/repayments`
- `GET /api/history` (PostgreSQL si disponible, sinon rapports de la session courante)
- `POST /api/analyze` et `POST /api/scenarios` avec `features`, `financial_context`, `client_id` optionnel, `explain`.

Les analyses restent en mémoire tant que le processus existe. L'API peut également enregistrer le résumé du rapport et ses contributions SHAP dans `public.web_analysis_history` si `DATABASE_URL` et la migration `database/week7_web_history.sql` sont configurées. La réponse distingue `persisted`, `not_configured` et `unavailable`; l'échec d'écriture ne transforme pas une analyse en succès de persistance. Sans base disponible, l'interface signale le mode mémoire uniquement. Aucune authentification, chiffrement de transport ni protection multi-utilisateur : le service doit rester local et ne jamais être publié sur un réseau, utilisé avec de vraies données client ou considéré comme système de production. Aucun paquet supplémentaire n'est requis.

## Limites

- Données uniquement synthétiques, représentativité réelle non établie.
- Les attributs démographiques supplémentaires sont descriptifs et ne modifient pas le score.
- SHAP est celui de l'implémentation existante (PermutationExplainer), approximatif et non causal.
- Les niveaux risque et seuils financiers sont expérimentaux.
- Les remboursements historiques sont descriptifs et sont postérieurs à l'octroi; ils ne sont pas envoyés au scoring.
- La fiche PDF utilise la fonction d'impression du navigateur; aucun PDF signé n'est produit.
- L’historique PostgreSQL a été testé sur PostgreSQL 18.4 : une analyse et un scénario du client synthétique 100001 ont été persistés et retrouvés après redémarrage le 12 décembre 2026.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_web_platform.py -q
.\.venv\Scripts\python.exe -m pytest -q
```

Le test d'inférence exécute réellement les trois artefacts et le calcul SHAP; il ne compare pas les sorties à des métriques inventées.
