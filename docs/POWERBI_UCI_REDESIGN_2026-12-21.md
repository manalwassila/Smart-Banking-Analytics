# Refonte visuelle Power BI UCI Taiwan — 21 décembre 2026

## Périmètre et sauvegarde

La refonte porte sur le projet `dashboard/Smart_Banking_Analytics_UCI_Project`. Avant les modifications de cette passe, le projet complet a été copié dans `dashboard/backups/uci_redesign_pre_refonte_20261221_final/`. Les 184 fichiers ont été copiés et le nombre de fichiers a été vérifié.

Le projet Power BI synthétique n’a pas été modifié. Les datasets, PostgreSQL, le modèle ML et l’application web n’ont pas été modifiés. Le dossier de définition sémantique UCI est identique à la sauvegarde, donc les mesures DAX, les requêtes Power Query, les relations et les définitions de tables sont inchangées.

## Refonte des huit pages

Le thème du rapport utilise désormais une palette bleu marine `#0F172A`, bleu `#2563EB`, turquoise `#14B8A6`, cyan complémentaire `#06B6D4`, blanc et gris clair `#F8FAFC`. La typographie Segoe UI est définie pour les titres, le texte, les boutons et les cartes KPI. Les valeurs KPI sont plus saillantes et les libellés disposent d’une hiérarchie lisible. La navigation latérale reste présente sur les huit pages, avec numéros, libellés métier et couleur bleue pour la page active. Les pages gardent leur format 1920 × 1080, soit 16:9, avec des visuels agrandis et alignés.

Les huit pages conservées sont la vue exécutive, l’analyse des clients, l’analyse financière, les comportements de paiement, l’analyse du risque, les performances Machine Learning, l’IA explicable et erreurs, puis la qualité et gouvernance. Les mesures ML et leurs visuels n’ont pas été recalculés ni remplacés.

## Correction des filtres et agrégations exécutives

La mesure `[Nombre de clients]` reste `DISTINCTCOUNT('Client Profile'[Identifiant client])`. La table `Default Distribution` est déconnectée de `Client Profile`. L’ancien donut exécutif utilisait cette table agrégée, ce qui lui permettait d’afficher 30 000 clients même lorsque le slicer sur le niveau d’études réduisait la carte KPI à 51.

Le donut utilise maintenant `Client Profile[Défaut le mois suivant]` et la mesure existante `[Nombre de clients]`, de sorte que le slicer applique un contexte cohérent. Le contrôle de données déjà réalisé indiquait 30 000 clients au total et, pour le code d’études UCI 6 (« Inconnu »), 51 clients, dont 43 sans défaut et 8 avec défaut. Le taux correspondant est 8 / 51, soit 15,69 %.

Le graphique de taux de défaut par âge utilise désormais la catégorie de `Client Profile` et la mesure existante `[Taux de défaut observé]`. Le graphique des factures et remboursements mensuels utilise `Monthly History[Période]` et les montants détaillés avec une agrégation moyenne, afin de rester filtrable par profil client et d’agréger les lignes sous-jacentes. Les formules DAX et Power Query n’ont pas été modifiées.

Les unités financières TWD restent indiquées dans les noms de colonnes et les visuels. Les cartes KPI et les métriques RF-B/OOF conservent leurs sources et mesures dynamiques.

## Générateur

`dashboard/scripts/build_uci_powerbi.py` a été mis à jour pour reproduire la palette, Segoe UI, les titres métier, l’alignement 16:9 et les bindings de la vue exécutive. Il n’a pas été exécuté pendant cette opération afin d’éviter une reconstruction et une connexion/actualisation PostgreSQL. Les changements présents dans le rapport ont été réalisés directement dans les définitions PBIR.

## Validation exécutée

Commande : `python dashboard/scripts/validate_uci_powerbi.py`

- PBIP/PBIR : valide, 8 pages, 36 visuels de données, 4 images et 64 boutons de navigation.
- Sérialiseur TMDL : valide, 23 tables et 6 relations.
- Métadonnées TOM : valides, 6 relations actives, aucune inactive, bidirectionnelle ou plusieurs-à-plusieurs.
- Colonnes TOM : valides, 18 colonnes calculées, 3 colonnes calculées de table et 203 colonnes de données.
- Analyseur DAX Microsoft : valide, 61 expressions.
- `tests/test_uci_powerbi_project.py` : 11 tests réussis.
- `dashboard/scripts/build_uci_powerbi.py` : compilation Python réussie.
- Les tests vérifient explicitement le thème, les champs du donut, du graphique d’âge et du graphique mensuel, ainsi que le maintien des changements dans les spécifications du générateur.

## Vérification visuelle

Power BI Desktop n’a pas été lancé dans cette session. Les validateurs vérifient les schémas et bindings PBIP/PBIR, mais ils ne rendent pas les pages. Il reste donc à ouvrir `dashboard/Smart_Banking_Analytics_UCI_Project/Smart_Banking_Analytics_UCI.pbip` dans Power BI Desktop pour vérifier le rendu effectif, la lisibilité des titres et l’absence de défilement indésirable sur les huit pages. Il convient en particulier de contrôler le filtre niveau d’études et la cohérence des trois graphiques de la vue exécutive.


## Dernières retouches de présentation

Une sauvegarde de l’état courant avant cette passe se trouve dans `dashboard/backups/uci_redesign_pre_final_tweaks_20261221/` (184 fichiers vérifiés). Sept slicers présents sur les huit pages ont été configurés en liste déroulante compacte. La page Performance ML n’a pas de slicer et reste ainsi, pour préserver sa fonctionnalité existante. Les libellés de filtre ont été raccourcis et leurs largeurs adaptées.

Les unités d’affichage des valeurs de cartes sont forcées à « aucune », afin que les effectifs gardent leur précision entière au lieu d’être abrégés en K/M. Les libellés de carte autorisent le retour à la ligne. Les cartes KPI sont moins hautes et les graphiques occupent davantage l’espace disponible. Les titres et sous-titres ont été raccourcis, les légendes monétaires utilisent « Facturé (TWD) » et « Remboursé (TWD) ».

Le générateur applique également le mode liste déroulante, les unités sans abréviation, les libellés courts, les hauteurs compactes et les alias TWD. Le validateur Power BI passe, le générateur compile, et `tests/test_uci_powerbi_project.py` compte désormais 13 tests réussis. Une vérification géométrique des visuels des huit pages ne détecte ni chevauchement ni élément hors canevas. Le rendu typographique, le comportement effectif du slicer et les barres de défilement restent à confirmer dans Power BI Desktop, qui n’a pas été ouvert pendant cette session.


## Identité visuelle bancaire premium

La palette du rapport UCI et de son générateur est maintenant bleu nuit `#14283F`, bleu pétrole `#287D8E`, doré `#D4A853`, gris perle `#F4F6FA` et blanc. Les états favorables utilisent l’émeraude `#16866B` et les défauts/alertes le rouge doux `#C75B63`. La navigation active est dorée avec texte bleu nuit, les autres entrées sont bleu nuit avec texte blanc. Le petit texte d’accent reste pétrole pour préserver le contraste. Seuls le thème et les styles PBIR ont été recolorés, sans modification de modèle ou de bindings.

Une sauvegarde de l’état précédant cette palette est conservée dans `dashboard/backups/uci_redesign_pre_premium_palette_20261221/` (184 fichiers vérifiés). Les validateurs PBIP/PBIR et TMDL restent valides, et les 14 tests ciblés passent. Power BI Desktop n’a pas été ouvert. La palette est validée dans les fichiers PBIR et le thème, mais son rendu final à l’écran reste à inspecter dans Desktop.
