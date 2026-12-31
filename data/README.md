# Données

| Dossier ou fichier | Contenu | Dans Git |
|---|---|---|
| `corpus/` | 49 PDF synthétiques et `manifest.json` (métadonnées et groupes) | oui |
| `source/` | Rapport UNICEF Bulgarie 2024, document secondaire | oui |
| `reranker/` | Exemples générés, plus `relecture_100.csv` à relire | oui |
| `evaluation/` | 150 scénarios et photos générées | oui |
| `users.json` | Comptes fictifs, mots de passe hachés | oui |
| `maintenance_seed.json` | Historique et tickets fictifs | oui |
| `uploads/`, `extracted/`, `qdrant/`, `tessdata/`, `*.db` | Fichiers créés sur la machine | non |

`make corpus` recrée les PDF à l'identique. Les équipements et leurs valeurs sont inventés.

Source du rapport : UNICEF Bulgaria,
[Annual Report 2024](https://www.unicef.org/bulgaria/en/media/21401/file/Annual%20Report%20UNICEF%20Bulgaria%202024_EN.pdf).
