# Semaine 8 — Provenance et qualité des données

## Décision

La provenance opérationnelle du dataset et de son générateur n'est pas établie. Les CSV sont décrits comme synthétiques dans le README, mais le dépôt ne contient ni générateur, ni graine, ni source amont, ni contrat de production/versionnement, ni journaux de création ou d'ingestion. L'historique des remboursements présente une incohérence systématique entre le champ `PAYMENT_DELAY_DAYS` et les dates. Les dates disponibles permettent de produire une variable dérivée de différence calendaire, mais pas de prouver la règle de génération, la présence d'horodatages intrajournaliers, ni la disponibilité au moment d'une demande.

Par conséquent :

- les CSV bruts et `TARGET` n'ont pas été modifiés ;
- aucune recherche d'hyperparamètres ni aucun réentraînement n'a été lancé ;
- aucun historique n'est déclaré fiable pour l'intégration à partir du seul cutoff de date ;
- le modèle actif et son repli restent inchangés ;
- un fichier dérivé d'audit conserve côte à côte la valeur source et la différence calculée depuis les dates. Il ne s'agit pas d'une correction validée pour l'entraînement.

## 1. Provenance recherchée

Le README décrit le jeu comme « entièrement synthétique » et pédagogique, avec 50 000 demandes, 82 500 crédits historiques, 600 000 échéances et 300 000 observations mensuelles. `dataset_summary.json` confirme `synthetic_only=true` et une prévalence de `TARGET=1` de 18,88 %. Ce sont des déclarations de documentation, pas une provenance indépendante.

Les deux notebooks présents portent uniquement les métadonnées génériques du kernel Jupyter Python 3.13.5. Aucun notebook ni script de génération de `data/raw/*.csv`, de TARGET ou des échéances n'a été trouvé. `notebooks/prepare_week3.py` valide et prépare les tables ; il indique qu'il ne supprime pas les outliers, mais ne génère pas le dataset.

L'historique Git contient neuf commits accessibles. Les CSV bruts apparaissent pour la première fois ensemble dans le commit initial `f0f7763` du 18 novembre 2026. Il n'existe pas de commit antérieur de génération, de lien amont, de graine, de manifeste d'exécution ou d'historique de versions des lignes. Le changelog v2.0 indique que les labels des demandes ont été préservés lors de l'enrichissement, sans documenter comment le dataset initial ou TARGET ont été créés. Les empreintes SHA-256 des sources auditées sont conservées dans `source_data_quality_findings.json`.

**Conclusion de provenance :** l'origine la plus précise démontrable est « dataset pédagogique synthétique, déjà présent au commit initial ». L'algorithme qui a généré les lignes, les mécanismes de TARGET, les tirages aléatoires et les relations entre tables restent inconnus.

## 2. Audit de PAYMENT_DELAY_DAYS

La règle calculée pour cet audit est `(PAYMENT_DATE - DUE_DATE).days`, en jours calendaires, les CSV contenant des dates sans heure.

| Contrôle sur 600 000 remboursements | Résultat |
|---|---:|
| Source égale à la différence des dates | 110 411 (18,40 %) |
| Écart | 489 589 (81,60 %) |
| Écarts avec paiement et échéance le même jour et valeur source négative | 489 589 |
| Écarts hors de ce motif | 0 |
| Retards positifs dont la valeur source égale la différence des dates | 90 992 |
| `IS_LATE_PAYMENT` égale au signe positif de la différence des dates | 600 000 / 600 000 |

Pour les **447 927** paiements dont échéance et paiement précèdent la demande, sur tous les clients, le même motif donne exactement **365 716** écarts. Dans le sous-ensemble des 39 975 demandes train+validation de la partition temporelle (date frontière exclusive : 2025-05-26), on compte 328 937 remboursements antérieurs et 268 628 écarts. Le dernier bloc temporel réservé (20 %) n'a pas été utilisé pour les associations avec TARGET.

Les valeurs sources discordantes sont des entiers de −1 à −10. Elles ne sont pas des unités différentes des retards positifs : pour chaque ligne discordante, les deux dates visibles sont égales ; pour les lignes avec `PAYMENT_DATE > DUE_DATE`, `PAYMENT_DELAY_DAYS` égale le nombre de jours entre les dates. La corrélation globale source/date est positive, mais l'accord exact n'est que de 18,4 %. Le flag de retard suit exactement la comparaison entre dates, et non le signe des valeurs sources négatives.

**Cause établie :** incohérence interne entre le délai source et les dates jour. **Cause génératrice non établie :** les données ne permettent pas de choisir entre un décalage intrajournalier perdu par troncature, une règle synthétique d'avance de paiement, ou une erreur de génération. Aucune preuve ne soutient une conversion d'unité. Il serait infondé d'affirmer plus précisément une cause.

### Couche dérivée

`derived/repayments_date_derived.csv` contient `SK_ID_INSTALMENT`, les deux dates, la valeur source, la différence calendaire et un statut d'accord. Aucune ligne ne disparaît ; aucune valeur source n'est écrasée ; TARGET n'est pas joint. Cette couche rend le calcul reproductible et visible. Les lignes `SAME_CALENDAR_DATE_WITH_NEGATIVE_SOURCE_DELAY` sont signalées comme non résolues, et la colonne dérivée n'est pas approuvée comme feature : la convention à la journée est cohérente avec `IS_LATE_PAYMENT`, mais l'absence de règle source et d'heures empêche de valider la signification des −1 à −10.

## 3. Relations des historiques avec TARGET

Les statistiques suivantes sont descriptives, calculées sur les 80 % de dates initiales (train et validation), et explicitement marquées non utilisées pour sélectionner un modèle. Elles n'établissent ni causalité, ni provenance de label, ni disponibilité opérationnelle.

| Groupe temporel / variable agrégée | AUC univariée descriptive | Lecture |
|---|---:|---|
| Remboursements strictement antérieurs, taux de retard recalculé depuis les dates | 0,799 | association forte avec TARGET ; informations de saisie/ingestion et mécanisme de cible inconnus |
| Remboursements strictement antérieurs, nombre de retards | 0,773 | association notable ; mêmes réserves temporelles et de génération |
| Bureau : dernière utilisation antérieure | 0,653 | association modérée ; MONTH_DATE ne prouve pas la date de disponibilité du snapshot |
| Bureau : dernier nombre de paiements manqués sur 12 mois | 0,738 | association forte ; définition de la fenêtre et horodatage de capture non documentés |
| Bureau : dernier montant en retard | 0,593 | association modérée-faible ; as-of non démontré |
| Historique de crédit antérieur : nombre, montant initial, durée, arriéré max et encours moyens | environ 0,488–0,503 | pas de signal univarié substantiel pour ces agrégats dans cet audit |
| Remboursements postérieurs à la demande : taux de retard recalculé | 0,709 | résultat futur et donc strictement interdit comme feature au scoring de la demande |

Les groupes TARGET=1 ont davantage de retards recalculés dans les événements de remboursement antérieurs **et** postérieurs. La table montre ainsi que TARGET et les événements synthétiques partagent une structure prédictive forte, mais les fichiers ne précisent pas si cette relation vient d'un risque latent commun, d'une règle de génération partagée, ou d'un mécanisme de label dérivé des mêmes événements. Ce manque de traçabilité rend les résultats expérimentaux insuffisants pour certifier que les variables historiques prédisent un événement défini indépendamment.

Les dates `CREDIT_START_DATE`, `MONTH_DATE`, `DUE_DATE` et `PAYMENT_DATE` permettent une exclusion chronologique conservatrice. Elles n'attestent pas les dates d'extraction du bureau, de saisie, de disponibilité en décision, de publication des paiements ou de correction tardive. Un cutoff événementiel strict réduit une forme de fuite, sans démontrer l'absence de fuite de données.

Autre limite de jointure démontrable : `repayments.csv` porte `SK_ID_INSTALMENT` et `SK_ID_CURR`, mais pas `SK_ID_BUREAU` ni d'identifiant de demande/prêt auquel rattacher l'échéance. Le simple rattachement par client ne permet donc pas de prouver que les échéances sont celles d'un prêt antérieur distinct de la demande dont TARGET décrit le résultat.

## 4. Vérification des 12 variables du modèle actif

Les 12 entrées du modèle actif ont été comparées au schéma source et aux métadonnées du dépôt. Toutes les colonnes existent. Aucune n'a de journal de capture ou de date as-of. Les trois champs de la demande sont cohérents avec l'intake par leur sémantique, mais cela reste une justification de schéma, pas une preuve d'horodatage système. Les neuf autres proviennent de `financial_profiles.csv`, table décrite comme un profil/snapshot ; leur disponibilité avant la demande ne peut pas être établie.

Le détail variable par variable est dans `active_model_12_availability.csv`. En particulier, `AVG_ACCOUNT_BALANCE_MAD` n'a ni fenêtre d'agrégation documentée, ni période de validité ; les deux variables ajoutées en v2.0 n'ont pas de date as-of non plus. Les variables dérivées de cette allowlist héritent de la même incertitude.

## 5. Correction, entraînement et décision

Les dates permettent seulement de **recalculer une différence calendaire visible**. Comme le dépôt ne documente pas la sémantique exacte des valeurs négatives et ne conserve pas d'horodatages intrajournaliers, la couche dérivée est une piste d'audit, pas une réparation certifiée. Pour lever le doute, il faudrait le générateur exact ou la spécification des champs, les timestamps complets et fuseaux, les règles d'arrondi, les identifiants de version et la date `available_at`/`ingested_at` de chaque observation historique.

Aucune nouvelle variable n'est démontrée disponible en décision : les candidats D/E ne sont donc pas réentraînés. Cette décision évite de présenter un score amélioré mais non défendable comme une amélioration réelle. Les modèles actifs, l'application, la base PostgreSQL et le modèle Power BI n'ont pas été modifiés.

### Stratégie de remplacement si la traçabilité reste impossible

Sans télécharger ou substituer quoi que ce soit maintenant, la voie la plus sûre est de sélectionner **un seul** dataset de risque de crédit avec documentation de provenance/licence, date d'observation et d'issue, définition explicite du défaut et informations de disponibilité temporelle. Avant acquisition, établir un contrat de mapping vers le schéma existant et un registre des exclusions/fenêtres temporelles ; conserver les interfaces du pipeline, les services de prédiction, les journaux d'analyse et les contrats PostgreSQL/BI en remplaçant seulement l'adaptateur et le modèle. La définition de cible de ce dataset doit rester distincte de la TARGET synthétique et être évaluée comme une population différente, sans concaténation ni transfert direct de seuils. Réautorisation de l'utilisateur requise avant tout téléchargement, conformément à la consigne.

## Artefacts et reproductibilité

- `audit_source_data_quality.py` — audit reproductible, lecture seule sur `data/raw/`.
- `source_data_quality_findings.json` — nombres de contrôle, frontière temporelle, empreintes SHA-256.
- `active_model_12_availability.csv` — audit de disponibilité de chaque entrée active.
- `source_target_associations_descriptive.csv` — écarts/ROC-AUC univariées descriptives ; dernière période réservée exclue.
- `derived/repayments_date_derived.csv` — couche dérivée non destructive, sans TARGET.

Exécution : `\.venv\Scripts\python.exe reports/week8/ml_optimization/audit_source_data_quality.py` depuis la racine du dépôt.
