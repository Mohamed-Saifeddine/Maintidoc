# Note de cadrage et architecture

## Objectifs

MAINTiDOC aide un technicien à retrouver une information dans la documentation de maintenance. Il
répond en français avec des références vérifiables, consulte l'historique des interventions et
prépare un ticket. Une personne valide toujours la création du ticket.

| Élément | Périmètre réalisé |
|---|---|
| Utilisateurs | Techniciens (pompes, convoyeurs) et responsable, comptes fictifs |
| Corpus | 49 PDF synthétiques en français sur deux familles, plus un rapport UNICEF réel |
| Entrées | Questions en français, photos, documents PDF |
| Sorties | Réponses sourcées, clarifications, brouillons de tickets |
| Outil externe | Serveur MCP de maintenance fictif |
| Action sensible | Création d'un ticket après approbation explicite |
| Hors périmètre | Pilotage de machines, diagnostic garanti, intervention autonome |

## Architecture

```mermaid
flowchart TD
    U[Technicien ou responsable] --> UI[Interface Streamlit]
    UI -->|jeton de session| API[API FastAPI<br/>identité, groupes, quotas]
    API --> W[Workflow LangGraph]
    W --> R[RAG multimodal]
    W --> O[Ollama<br/>qwen3.5 9B et Qwen2.5-VL 7B]
    W --> C[Client MCP]
    R --> Q[(Qdrant<br/>filtre par groupe)]
    R --> K[Reranker multilingue]
    C --> S[Serveur MCP<br/>contrôle à chaque appel]
    S --> H[(Historique et tickets<br/>SQLite)]
    API --> P[(Métadonnées<br/>SQLite ou PostgreSQL)]
    API --> F[(Fichiers<br/>disque ou MinIO)]
```

## Déroulement d'une demande

```mermaid
flowchart LR
    A[Vérifier les accès] --> B[Analyser la demande]
    B -->|photo| C[Observer la photo]
    B --> D[Rechercher les sources]
    C --> D
    D -->|preuves insuffisantes| X[Clarification ou refus]
    D -->|si nécessaire| E[Historique via MCP]
    D --> F[Rédiger la réponse]
    E --> F
    F --> G[Vérifier les preuves]
    G -->|ticket demandé| T[Brouillon]
    T --> V{Approbation humaine}
    V -->|oui| Z[Créer via MCP]
    V -->|non| N[Aucune création]
```

## Flux de données

1. **Indexation.** Les PDF sont découpés en passages, tableaux, images et figures. Tesseract lit les
   pages scannées. Chaque élément garde le document, sa version, la page, l'équipement et les
   groupes autorisés.
2. **Recherche.** Le filtre par groupe fait partie de la requête Qdrant : un passage interdit n'est
   jamais récupéré. Les résultats texte et image sont fusionnés par Reciprocal Rank Fusion, puis
   les passages sont reclassés.
3. **Réponse.** Les sources sont numérotées. Le modèle cite ces numéros et le code les relie aux
   vrais identifiants. Un second appel vérifie que les preuves soutiennent la réponse.
4. **Action.** L'approbation est signée pour un utilisateur, un contenu exact et une durée limitée.
   Une clé d'idempotence empêche les doublons.
5. **Journal.** Seuls les accès, versions, durées et compteurs sont gardés, sans question ni réponse.

Les modèles tournent localement avec Ollama : les questions et les documents ne quittent pas la
machine. Internet ne sert qu'au premier téléchargement des modèles et des paquets.

## Risques

| Risque | Mesure | Ce qui reste |
|---|---|---|
| Réponse fausse mais convaincante | Citations, contrôle des preuves et des nombres | Le contrôle est fait par un modèle : le technicien doit ouvrir la source |
| Fuite entre équipes | Filtre dans la requête, puis à l'ouverture et dans le serveur MCP | Comptes fictifs, pas d'annuaire d'entreprise |
| Ticket non voulu | Approbation liée à l'utilisateur et au contenu | L'approbation en attente est perdue au redémarrage |
| Injection de prompt | Contenus traités comme des données, phrases suspectes retirées et signalées | Le filtre repose sur des motifs : une formulation nouvelle peut passer |
| Photo ambiguë | Demande de clarification | Le modèle peut mal lire une couleur ou une plaque |
| Machine lente ou saturée | 60 s, 6 appels modèle et 3 appels MCP au maximum | Une seule demande à la fois |
