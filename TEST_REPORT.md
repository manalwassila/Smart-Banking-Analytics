# Rapport final de tests — Smart Banking Analytics

Date de clôture : 12 décembre 2026. Les résultats complets ci-dessous ont été communiqués par l’utilisateur après libération de l’espace disque; ils n’ont pas été réexécutés par l’assistant lors de cette mise à jour documentaire.

## Résultats définitifs

| Contrôle | Résultat | Provenance / détail |
|---|---|---|
| Suite pytest complète | **43 passed, 3 warnings, 20,15 s** | Résultat communiqué par l’utilisateur. Aucun échec signalé. |
| Deux tests précédemment bloqués | **2 passed in 7.80s** | Résultat communiqué par l’utilisateur après récupération d’espace disque. |
| Warnings | 3 `PendingDeprecationWarning` | Émis par le code couleur SHAP/Matplotlib; avertissements non bloquants communiqués lors de la suite. |
| Tests Power BI PBIP | Six pages, 53 visuels et références sémantiques | Validations structurelles du projet et de la suite. Cela ne constitue pas une inspection visuelle de chaque graphique après actualisation. |
| Validation PostgreSQL BI | Passée | 9 tables sources, 13 clés étrangères publiques, 14 vues, 50 000 demandes, 15 492 prédictions et 60 explications. |
| Persistance Web | Passée | GET `/api/health`, GET `/api/history`, insertion d’une analyse et d’un scénario, lecture SQL et récupération après redémarrage vérifiées précédemment. |
| Ratio financier | Test de régression passé | `HOUSEHOLD_EXPENSE_RATIO` concorde avec la formule vérifiée sur 50 000 lignes. |
| Power BI Desktop | Actualisation manuelle effectuée | Confirmée par l’utilisateur. L’assistant n’a pas ouvert le PBIP ni inspecté visuellement les pages après actualisation. |

## Historique du blocage de ressources

Lors d’un contrôle antérieur, les deux tests qui écrivent des sorties volumineuses dans un dossier temporaire avaient échoué avec `OSError: [Errno 28] No space left on device`. Après libération d’espace, l’utilisateur a confirmé les deux réussites puis la suite complète à 43 tests réussis. Ce blocage est résolu selon ces vérifications finales.

## Commandes de reproduction

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe src/bi/validate_bi.py
```

La commande BI exécute les validations PostgreSQL configurées localement; elle n’effectue ni réimport, ni migration. La validation manuelle Power BI reste distincte des tests automatisés.
