# Audit PBIX/PBIR et prérequis d’édition

Date de contrôle : 2026-12-02.

## Fichiers réellement présents

- `Smart_Banking_Analytics.pbix` existe (42 755 935 octets).
- Aucun `.pbip`, `.pbir`, `.tmdl`, dossier `*.Report` ou `*.SemanticModel` n'existe sous `dashboard/` ni dans le dépôt au moment de l'audit.
- Le PBIX est conservé intact. Avant toute évolution, une copie a été faite dans `dashboard/backups/Smart_Banking_Analytics_pre_pbip_20261202.pbix`; SHA-256 identique pour l'original et la copie : `699DEC140C597CB12EAE290E1B17614FE2E64BBA6DE755A52195D6D5AD8AE473`.

## Définition intégrée au PBIX

Le PBIX est un conteneur lisible en ZIP et contient déjà `Report/definition/`, `pages/pages.json`, un `page.json` et huit `visual.json`. Il s'agit du format amélioré PBIR intégré au conteneur PBIX, mais le rapport n'est pas encore un projet PBIP éditable comme arborescence; il ne fournit aucun TMDL externe. Les JSON intégrés sont valides syntaxiquement. Page réellement trouvée : `01 - Vue globale bancaire` (1920 × 1080).

La page contient huit visuels : un visuel carte avec cinq projections de mesures, un donut, une courbe, deux graphiques circulaires/barres, deux segments et un texte. Les références existantes visibles sont : `Montant moyen des crédits`, `Montant total des crédits`, `Taux de défaut`, `Nombre de demandes`, `Dossiers évalués`, `Statut de remboursement`, et les colonnes `credit_type` et `application_date`. Ceci confirme la présence d'une première page, mais ne permet pas d'inférer la composition exacte des autres tables/relations/mesures du modèle binaire.

Le modèle sémantique se trouve dans l'entrée binaire `DataModel`; aucun fichier TMDL n'est fourni dans le dépôt. Les cardinalités, directions des huit relations, types complets et définitions DAX ne peuvent donc pas être audités à partir des fichiers externes actuellement disponibles. Les références des visuels confirment seulement quelques champs/mesures de la page existante.

## Version et édition externe

L'exécutable installé rapporte `2.160.1151.0 (26.11)`. Microsoft documente l'édition externe des fichiers PBIP/PBIR, avec projet sauvegardé; la détection/recharge externe et le Desktop Bridge sont documentés comme fonctionnalités en préversion. La documentation exige une version Desktop d'août 2026 ou plus récente pour ce workflow. Voir les liens Microsoft dans le rapport de session.

Le binaire `PBIDesktop.exe` existe, mais la fenêtre Desktop Bridge/GUI n'a pas pu être pilotée dans cette session (runtime de contrôle Windows introuvable). Aucune CLI `powerbi-desktop` ni aucun outil `pbi-tools`/Tabular Editor n'a été trouvé dans le PATH ou les dossiers Desktop examinés. Aucun PBIR/TMDL n'a donc été modifié ou généré.

## Étape minimale nécessaire

Ouvrir `Smart_Banking_Analytics.pbix` dans Power BI Desktop, puis **Fichier > Enregistrer sous > Projet Power BI (.pbip)** et enregistrer le projet dans `dashboard/Smart_Banking_Analytics_Project/`. Cette opération est effectuée par Power BI Desktop, qui sérialise le modèle en TMDL et le rapport PBIR. Elle ne modifie pas l'original PBIX. Une fois l'arborescence présente, les visualisations PBIR peuvent être générées automatiquement, puis rechargées/validées dans Desktop. Les fichiers `report.json` PBIR-Legacy ne sont pas édités à l'extérieur.

Ne pas convertir le PBIX à la main en renommant ou décompressant des fichiers: il manque le TMDL source du modèle et une structure PBIP valide doit pointer vers le modèle correspondant.
