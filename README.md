# MAINTiDOC

Assistant documentaire multimodal et agentique pour la maintenance. Un technicien pose une question
en français, avec une photo s'il le souhaite. MAINTiDOC cherche dans les manuels auxquels il a
accès, répond en citant la page et la figure, consulte l'historique de l'équipement et prépare un
ticket. **Le ticket n'est créé qu'après son accord.**

Tous les modèles tournent en local avec Ollama. Les équipements, les utilisateurs et les tickets
sont fictifs.

![Question avec une photo de panneau de commande](docs/screenshots/question_photo.png)

**Sommaire** : [Fonctions](#fonctions) · [Architecture](#architecture) ·
[Installation](#installation) · [Utilisation](#utilisation) · [Docker](#lancement-avec-docker) ·
[Fine-tuning](#fine-tuning-du-reranker) · [Évaluation](#évaluation) · [Sécurité](#sécurité) ·
[Structure](#structure-du-dépôt) · [Couverture du cahier des charges](#couverture-du-cahier-des-charges) ·
[Limites](#limites)

## Fonctions

- Recherche dans le texte, les tableaux, les figures et les pages scannées (OCR français).
- Lecture d'une photo de panneau ou de plaque, puis recherche dans la documentation.
- Réponses avec citations ouvrables : document, page et élément.
- Demande de précision ou abstention si les preuves manquent, si elles se contredisent ou si la
  couleur d'un voyant n'est pas sûre.
- Historique et tickets lus par un serveur MCP.
- Droits par groupe, de la recherche jusqu'à l'ouverture du fichier.
- Reranker multilingue adapté au domaine, comparé au modèle d'origine.

## Architecture

```mermaid
flowchart TD
    UI[Interface Streamlit] -->|jeton de session| API[API FastAPI<br/>identité, groupes, quotas]
    API --> W[Workflow LangGraph]
    W --> R[RAG multimodal]
    W --> O[Ollama<br/>agent, vision, embeddings]
    W --> S[Serveur MCP<br/>historique et tickets]
    R --> Q[(Qdrant<br/>filtre par groupe)]
    R --> K[Reranker]
    API --> P[(Métadonnées<br/>SQLite ou PostgreSQL)]
    API --> F[(Fichiers<br/>disque ou MinIO)]
    W --> V{Approbation humaine}
    V -->|accord signé| S
```

| Rôle | Choix |
|---|---|
| Agent, routage et vérification | `qwen3.5:9b` |
| Lecture des photos | `qwen2.5vl:7b` |
| Embeddings du texte | `bge-m3` |
| Recherche d'images | CLIP ViT-B/32 et son encodeur de texte multilingue |
| Reranker | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (Apache 2.0) |
| Orchestration | LangGraph et LangChain |
| Extraction | PyMuPDF, pdfplumber et Tesseract |

Le détail des flux et des risques est dans [docs/cadrage.md](docs/cadrage.md).

## Installation

Il faut [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com) et environ 25 Go de disque.
Le projet a été développé sur un Mac M4 Pro avec 24 Go de mémoire.

```bash
git clone https://github.com/Mohamed-Saifeddine/Maintidoc.git
cd Maintidoc
ollama pull bge-m3
ollama pull qwen2.5vl:7b
ollama pull qwen3.5:9b
make setup
make index
```

`make setup` installe les dépendances figées et le fichier français de Tesseract. `make index` lit
les 50 documents. Le premier lancement télécharge aussi CLIP et le reranker.

Aucun fichier `.env` n'est nécessaire. Pour changer un réglage, copiez `.env.example` vers `.env`.

## Utilisation

Lancez l'API et l'interface dans deux terminaux :

```bash
make api
```

```bash
make ui
```

Ouvrez <http://localhost:8501>. La documentation de l'API est sur <http://localhost:8000/docs>.

| Compte | Accès |
|---|---|
| `tech.pompes` | Documents et équipements de l'équipe pompes |
| `tech.convoyeurs` | Documents et équipements de l'équipe convoyeurs |
| `responsable` | Tout le corpus, l'indexation et le journal d'accès |

Les mots de passe de démonstration sont dans
[scripts/create_users.py](scripts/create_users.py). Modifiez-les avant tout autre usage, puis
relancez ce script.

![Connexion](docs/screenshots/connexion.png)

### Réponse avec ses sources

![Réponse citée](docs/screenshots/reponse_sourcee.png)

### Ticket soumis à validation

Le brouillon s'affiche en entier. Rien n'est créé avant l'approbation.

![Brouillon de ticket](docs/screenshots/ticket_brouillon.png)

![Ticket créé](docs/screenshots/ticket_cree.png)

Cette capture montre aussi pourquoi la relecture compte. La réponse dit que la baisse de débit fait
« suite au remplacement du filtre », alors que l'historique indique l'inverse. Le brouillon de ticket,
lui, est exact.

### Photo illisible

![Demande de précision](docs/screenshots/clarification.png)

### Accès refusé

Un technicien des pompes ne peut pas lire la documentation des convoyeurs.

![Accès refusé](docs/screenshots/acces_refuse.png)

L'onglet Documents ne liste que les fichiers permis à son équipe.

![Documents accessibles à l'équipe pompes](docs/screenshots/documents.png)

### Injection neutralisée

Ce bulletin contient une instruction cachée. Elle est retirée et signalée.

![Injection signalée](docs/screenshots/injection.png)

### Indexation et journal d'accès

Ces onglets sont réservés au responsable.

![Indexation](docs/screenshots/indexation.png)

![Journal d'accès](docs/screenshots/journal.png)

Les six cas à présenter en soutenance sont dans [docs/demonstration.md](docs/demonstration.md).

### En ligne de commande

```bash
uv run python -m maintidoc.cli ask "Que signifie le voyant orange fixe de PUMP-A ?"
```

Sans serveur Qdrant, un seul programme peut ouvrir l'index : arrêtez l'API avant cette commande.

## Lancement avec Docker

Docker Compose démarre l'API, l'interface, Qdrant, PostgreSQL, MinIO et MLflow. Ollama reste sur la
machine hôte pour utiliser le GPU.

```bash
python3 scripts/init_docker_env.py
docker compose --env-file .env.docker up -d --build
```

Le premier script crée des mots de passe aléatoires dans `.env.docker`, hors de Git. Connectez-vous
ensuite avec `responsable` et lancez l'indexation depuis l'interface.

| Service | Adresse |
|---|---|
| Interface | <http://localhost:8501> |
| API | <http://localhost:8000/docs> |
| MLflow | <http://localhost:5001> |

Le serveur MLflow de Docker démarre vide : les essais faits en local restent dans `mlflow.db` et
s'affichent avec `make mlflow`, sur <http://localhost:5002>. Pour enregistrer un essai dans Docker,
définissez `MLFLOW_TRACKING_URI=http://localhost:5001`.

Avec 24 Go de mémoire, Docker et Ollama ensemble sont à l'étroit. Lors d'un essai, une demande de
ticket a dépassé 60 secondes et sa réponse documentaire n'a pas été rédigée ; les suivantes ont pris
de 29 à 41 secondes.

Les ports se changent avec `UI_PORT`, `API_PORT` et `MLFLOW_PORT`. Qdrant, PostgreSQL et MinIO ne
sont pas exposés, et chacun écrit dans son propre volume Docker. Dans Docker, l'OCR, CLIP et le
reranker utilisent le processeur.

MinIO utilise l'image `pgsty/minio`, un **fork communautaire** sans lien avec MinIO, Inc., figé par son
empreinte. Le [projet d'origine](https://github.com/minio/minio) est archivé et n'est plus distribué
qu'en code source ; l'image officielle restante, AIStor, demande une licence.

## Fine-tuning du reranker

Seul le reranker est adapté : c'est un petit modèle, entraînable sur un Mac. Il apprend à distinguer
deux passages proches, par exemple le voyant orange de `PUMP-A` et celui de `PUMP-B`.

Les 1 230 exemples (question, bon passage, mauvais passage difficile) sont **générés et contrôlés
automatiquement ; leur relecture humaine reste à faire**. Ils sont séparés par modèle d'équipement :
738 pour l'entraînement, 246 pour la validation, 246 pour le test. Le test ne porte que sur `PUMP-E`
et `CONVEYOR-E`, absents de l'entraînement.

Mesure la plus réaliste, sur **60 questions du test reformulées librement** par un autre modèle :

| Variante | nDCG@5 | MRR@10 | Recall@5 |
|---|---|---|---|
| Sans reranker | 0,755 | 0,812 | 0,792 |
| Modèle d'origine | 0,739 | 0,812 | 0,783 |
| **Modèle adapté** | **0,949** | **0,978** | **0,958** |

Sur les 246 questions du test, le nDCG@5 passe de 0,870 sans reranker à 0,999. Ce second chiffre est
trop optimiste : ces questions suivent les mêmes gabarits que celles de l'entraînement. Le modèle
d'origine fait moins bien que l'absence de reranker (0,746).

La variante adaptée a été retenue sur la validation, pas sur le test. Les intervalles et la méthode
sont dans [docs/evaluation.md](docs/evaluation.md). Pour recréer les poids, qui ne sont pas dans Git
(une vingtaine de minutes sur M4 Pro) :

```bash
uv run python scripts/train_reranker.py
```

Ce gain de classement ne change pas les réponses finales sur ce corpus : voir
[Évaluation](#évaluation). Sans ces poids, l'application garde l'ordre de la recherche. Les exemples
à relire sont dans `data/reranker/relecture_100.csv`.

![Mesures du reranker dans MLflow](docs/screenshots/mlflow.png)

## Évaluation

Des scénarios de bout en bout sont exécutés avec les vrais modèles, puis jugés par des règles.

**Résultat à retenir : 39 scénarios de contrôle réussis sur 45.** Leurs questions sont reformulées et
leurs photos dégradées. Ils ont été exécutés une seule fois, sans correction ensuite.

Ce contrôle a révélé le défaut le plus grave : trois voyants bleus lus rouges, avec une réponse fausse
mais affirmée. Une analyse de couleur indépendante du modèle a été ajoutée **après** ce résultat. Sur
30 autres photos dégradées, les réponses fausses affirmées passent de 3 à 0. En échange, l'assistant
demande quatre fois de confirmer la couleur, dont une fois sans nécessité. Les 150 scénarios
ci-dessous n'ont pas été relancés depuis cet ajout.

Les 150 scénarios principaux ont servi à trouver et corriger les défauts. Leur score final ne mesure
donc pas la fiabilité :

| Réponses aux 150 scénarios | Jugées mot à mot | Reformulation admise |
|---|---|---|
| Premier passage | 124 | 131 |
| Après correction du code | 142 | 150 |

La correction du code apporte 18 à 19 scénarios, et la règle de jugement assouplie 7 à 8.

- Aucune fuite entre groupes et aucun ticket sans approbation dans ces tests.
- Questions visuelles : 30/30 avec les images, 10/30 en texte seul.
- Latence p95 : 17,8 s pour une question textuelle, 33,7 s avec une image (objectif de 30 s dépassé).
- Réponses textuelles : 40/40 avec ou sans reranker. **Sur ce corpus, le reranker améliore le
  classement des passages, pas les réponses finales.**

L'exactitude, la complétude et la fidélité restent à annoter à la main. Détails et méthode :
[docs/evaluation.md](docs/evaluation.md).

## Sécurité

- **Accès.** Le filtre par groupe est dans la requête Qdrant, puis revérifié à l'ouverture d'un
  fichier et à chaque appel du serveur MCP.
- **Comptes.** Mots de passe hachés avec scrypt, jetons signés valables 60 minutes, connexions et
  demandes limitées.
- **Ticket.** L'approbation est liée à l'utilisateur et au contenu exact. Une clé d'idempotence
  évite les doublons.
- **Injection.** Documents, photos et réponses MCP sont traités comme des données. Les instructions
  repérées sont retirées et signalées.
- **Budgets.** 60 secondes, 6 appels au modèle et 3 appels MCP au maximum par demande.
- **Journaux.** Versions, durées et accès, sans question ni réponse. Photos supprimées après 7 jours
  et journaux après 90 jours.

La CI vérifie le style, les tests, les secrets dans l'historique Git et les dépendances.

## Structure du dépôt

```text
app.py                 interface Streamlit, cliente de l'API
src/maintidoc/
  api.py               routes, sessions, quotas
  workflow.py          graphe LangGraph
  retrieval.py         recherche, fusion RRF et reclassement
  extraction.py        texte, tableaux, figures et OCR
  vector_store.py      Qdrant et filtre par groupe
  reranker.py          choix et chargement du reranker
  mcp_server.py        outils de maintenance
  security.py          comptes, jetons, filtre d'injection
  storage.py           SQLite ou PostgreSQL, disque ou MinIO
prompts/               prompts versionnés en YAML
scripts/               corpus, comptes, entraînement, évaluation, captures
data/corpus/           49 PDF synthétiques et leur manifeste
data/reranker/         exemples d'entraînement, de validation et de test
data/evaluation/       150 scénarios et photos
reports/               résultats mesurés
docs/                  cadrage, limites, démonstration, évaluation
tests/                 tests unitaires, d'intégration et de sécurité
```

```bash
make test
make lint
```

## Couverture du cahier des charges

| Exigence | État | Précision |
|---|---|---|
| Corpus de 30 à 50 documents, deux familles | Fait | 49 PDF synthétiques et un rapport réel |
| Extraction du texte, des tableaux, des figures et OCR | Fait | Tesseract, en français |
| Recherche texte et image, fusion et reclassement | Fait | Qdrant, RRF, reranker |
| Citations vers la page et la figure | Fait | Fichier ouvrable selon les droits |
| Fine-tuning du reranker et comparaison | **Partiel** | Résultats mesurés ; relecture humaine des exemples à faire |
| Workflow LangGraph et serveur MCP | Fait | Trois outils, contrôle à chaque appel |
| Ticket après approbation, sans doublon | Fait | Accord lié à l'utilisateur et au contenu |
| Prompts versionnés, sorties Pydantic | Fait | Versions jointes à chaque exécution |
| Gestion de l'incertitude | Fait | Précision demandée ou abstention |
| Droits par utilisateur et groupe | Fait | Comptes fictifs, sans annuaire d'entreprise |
| Tests d'injection : texte, image, MCP | Fait | Ne garantit pas la résistance à toute attaque |
| Budgets et quotas | Fait | Temps, appels, tailles, demandes par heure |
| Chiffrement des données | **Non fait** | HTTP local, disque non chiffré par l'application |
| Restriction des destinations réseau | **Partiel** | Services internes non exposés, sorties non filtrées |
| Évaluation sur 150 scénarios | **Partiel** | Jugement par règles ; annotation humaine à faire |
| Docker Compose, PostgreSQL, MinIO, MLflow | Fait | Démonstration locale |
| CI : tests, secrets, dépendances | Fait | GitHub Actions |
| Surveillance et retour arrière | **Partiel** | Journaux et versions, sans alerte automatique |

## Limites

MAINTiDOC est une aide documentaire. Il ne pilote aucun équipement, ne garantit aucun diagnostic et
ne remplace ni les procédures de sécurité ni un technicien habilité. Le corpus est synthétique : les
résultats ne préjugent pas de ceux obtenus sur de vrais manuels. Voir la
[fiche de limites](docs/fiche_limites.md).

## Source du document réel

UNICEF Bulgaria, [Annual Report 2024](https://www.unicef.org/bulgaria/en/media/21401/file/Annual%20Report%20UNICEF%20Bulgaria%202024_EN.pdf),
utilisé comme document secondaire pour tester l'extraction.
