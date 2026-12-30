# Revue des licences des dépendances

Revue effectuée le 15 décembre 2026 à partir de `requirements.txt`, des versions installées dans `.venv` et des métadonnées/avis de licence des projets. Ce document recense les dépendances directes du projet; la licence de chaque dépendance s'applique à son propre code et n'accorde aucun droit sur les données UCI ou sur le code du dépôt.

| Paquet direct | Version installée | Licence déclarée | Référence |
|---|---:|---|---|
| NumPy | 2.4.6 | BSD-3-Clause pour le projet, avec avis/licences additionnels pour composants inclus dans certaines roues binaires | [licence NumPy](https://github.com/numpy/numpy/blob/main/doc/source/license.rst), [métadonnées wheel PyPI](https://pypi.org/project/numpy/) |
| pandas | 3.1.2 | BSD-3-Clause | [PyPI pandas](https://pypi.org/project/pandas/) |
| scikit-learn | 1.9.1 | BSD-3-Clause | [PyPI scikit-learn](https://pypi.org/project/scikit-learn/) |
| XGBoost | 3.2.0 | Apache-2.0 | [PyPI XGBoost](https://pypi.org/project/xgboost/) |
| SHAP | 0.51.0 | MIT | [PyPI SHAP](https://pypi.org/project/shap/) |
| joblib | 1.6.0 | BSD-3-Clause | [PyPI joblib](https://pypi.org/project/joblib/) |
| SQLAlchemy | 2.1.9 | MIT | [PyPI SQLAlchemy](https://pypi.org/project/SQLAlchemy/) |
| psycopg | 3.3.9 | LGPL-3.0-only | [PyPI psycopg](https://pypi.org/project/psycopg/) |
| psycopg-binary | 3.3.9 | LGPL-3.0-only | [PyPI psycopg-binary](https://pypi.org/project/psycopg-binary/) |
| python-dotenv | 1.2.4 | BSD-3-Clause | [PyPI python-dotenv](https://pypi.org/project/python-dotenv/) |
| sqlparse | 0.6.1 | New BSD | [PyPI sqlparse](https://pypi.org/project/sqlparse/) |
| matplotlib | 3.11.2 | Python Software Foundation License (Matplotlib license agreement) | [PyPI matplotlib](https://pypi.org/project/matplotlib/) |
| seaborn | 0.13.2 | BSD (3-clause) | [PyPI seaborn](https://pypi.org/project/seaborn/) |
| JupyterLab | 4.6.6 | BSD-3-Clause / revised BSD | [PyPI JupyterLab](https://pypi.org/project/jupyterlab/) |
| pytest | 8.4.2 | MIT | [PyPI pytest](https://pypi.org/project/pytest/) |

La roue NumPy peut contenir des composants natifs redistribués sous des conditions propres; conserver les fichiers de licence/notice fournis avec la roue et ne réduire pas sa licence globale à une seule ligne BSD. Psycopg est sous LGPL; une redistribution binaire doit respecter les conditions LGPL, notamment conserver les avis et permettre le remplacement de la bibliothèque selon le mode de liaison/distribution concerné.

`requirements-lock.txt` épingle aussi les dépendances transitives. Le contrôle local a trouvé, pour chaque distribution verrouillée installée, soit une déclaration de licence, soit un fichier de licence dans ses métadonnées; cela n'équivaut pas à une revue juridique ligne par ligne de tous les avis tiers et bibliothèques natives. Pour une distribution d'un environnement empaqueté, produire un SBOM et un fichier NOTICE à partir des versions exactes à livrer, puis examiner les licences des composants natifs.

Le dépôt n'a pas de fichier racine `LICENSE`. Aucune licence de code n'a été appliquée; cette décision reste à l'auteur et à l'encadrant. Le dataset UCI reste soumis séparément à CC BY 4.0 et son attribution est dans le [README](../README.md).
