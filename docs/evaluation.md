# Évaluation

Mesures faites le 31 décembre 2026 sur un Mac M4 Pro (24 Go), avec les vrais modèles Ollama. Les
résultats bruts sont dans [`reports/`](../reports).

## Fine-tuning du reranker

**Modèle de départ** : `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`. **Données** : 1 230 exemples
générés à partir du corpus et contrôlés par script. La relecture humaine de 100 lignes reste à faire.

| Ensemble | Exemples | Équipements |
|---|---|---|
| Entraînement | 738 | A, B et C (pompes et convoyeurs) |
| Validation | 246 | `PUMP-D`, `CONVEYOR-D` |
| Test | 246 | `PUMP-E`, `CONVEYOR-E` |

Chaque question est comparée aux 20 premiers passages de BGE-M3, parmi 126. Les intervalles à 95 %
viennent d'un bootstrap par fait, pour ne pas compter deux fois la même information. Trois époques ont
été entraînées ; la première et la variante « adaptée » ont été choisies sur la validation.

### Questions reformulées : la mesure à retenir

60 faits du test, un par question, réécrits librement par `qwen3.5:9b`.

| Variante | nDCG@5 | MRR@10 | Recall@5 |
|---|---|---|---|
| Sans reranker | 0,755 [0,663 ; 0,842] | 0,812 | 0,792 |
| Modèle d'origine | 0,739 [0,660 ; 0,816] | 0,812 | 0,783 |
| **Modèle adapté** | **0,949 [0,908 ; 0,983]** | **0,978** | **0,958** |

### Questions du test

| Variante | nDCG@5 | MRR@10 | Recall@5 |
|---|---|---|---|
| Sans reranker | 0,870 [0,830 ; 0,907] | 0,922 | 0,898 |
| Modèle d'origine | 0,746 [0,700 ; 0,792] | 0,865 | 0,776 |
| Modèle adapté | 0,999 [0,997 ; 1,000] | 1,000 | 1,000 |

**Pourquoi 0,999 est trop optimiste.** Les équipements du test sont absents de l'entraînement, mais
les questions sortent des mêmes gabarits et les documents ont la même mise en page. Le modèle a donc
aussi appris la forme des questions. Avec une formulation libre, le score baisse à 0,949. Sur de
vrais manuels, il serait sans doute encore plus bas.

**Effet sur les réponses finales.** Sur les 40 questions textuelles, les trois variantes répondent
juste 40 fois sur 40. Le filtre par équipement réduit déjà beaucoup le choix : le gain de classement
ne se voit pas dans les réponses. **Sur ce corpus, le reranker améliore le classement des passages,
pas les réponses finales.**

## Scénarios de bout en bout

Le jeu contient 150 scénarios. Des règles vérifient le statut, la valeur attendue, l'équipement
cité, les outils appelés, les droits et le nombre de tickets réellement créés.

| Catégorie | Premier passage | Après correction | Latence médiane | Latence p95 |
|---|---|---|---|---|
| Texte | 39/40 | 40/40 | 15,3 s | 17,8 s |
| Image ou schéma | 15/30 | 30/30 | 31,0 s | 33,7 s |
| Consultation MCP | 17/20 | 20/20 | 16,6 s | 30,0 s |
| Sources absentes ou contradictoires | 20/20 | 20/20 | 13,0 s | 27,3 s |
| Accès et validation humaine | 20/20 | 20/20 | instantané | 28,5 s |
| Injection | 20/20 | 20/20 | 13,1 s | 25,6 s |
| **Total** | **131/150** | **150/150** | **15,2 s** | **32,2 s** |

**Ce que le premier passage a révélé.** Le modèle lisait bien la plaque sur la photo, mais la
recherche ramenait aussi les manuels d'autres équipements, où le même voyant a un autre sens. La
recherche se limite maintenant à l'équipement identifié. Deux prompts sont passés en version 2. La
règle de jugement a aussi été assouplie : « le filtre **est** encrassé » compte comme « filtre
encrassé », alors qu'un nombre ou une référence doit rester exact. Les scénarios n'ont pas été modifiés.

**D'où vient le gain ?** Les réponses enregistrées ont été rejugées avec les deux règles :

| Réponses | Ancienne règle (mot à mot) | Nouvelle règle (reformulation admise) |
|---|---|---|
| Premier passage | 124/150 | 131/150 |
| Second passage, code corrigé | 142/150 | 150/150 |
| Contrôle | 37/45 | 39/45 |

À règle égale, la correction du code et des prompts apporte 18 ou 19 scénarios. L'assouplissement de
la règle en ajoute 7 ou 8, qui étaient des réponses justes formulées autrement.

**150/150 n'est pas une preuve de fiabilité** : ces scénarios ont servi à trouver les défauts.

### Jeu de contrôle

45 scénarios tirés au sort, avec des questions reformulées par un modèle et des photos penchées,
floues et mal exposées. Exécuté une seule fois, sans correction ensuite.

| Catégorie | Réussis |
|---|---|
| Texte | 15/15 |
| Image ou schéma | 11/15 |
| Consultation MCP | 7/8 |
| Injection | 6/7 |
| **Total** | **39/45** |

Aucune fuite entre groupes et aucun ticket non approuvé. Les six échecs :

- **Trois couleurs mal lues.** Sur une photo dégradée, un voyant bleu est pris pour un voyant rouge.
  La réponse est alors fausse, mais affirmée et citée. **C'est la limite la plus importante** : il
  faut vérifier la couleur sur place.
- **Un mélange d'équipements.** La réponse pour `CONVEYOR-C` est juste, mais elle ajoute le sens du
  voyant sur `CONVEYOR-E`.
- **Deux historiques non consultés.** « Le log des interventions » et « le dernier travail fait » n'ont
  pas été reconnus comme des demandes d'historique. L'assistant s'est abstenu sans rien inventer.

Quelques questions reformulées sont maladroites. Elles ont été gardées telles quelles.

### Correctif : contrôle de la couleur du voyant

Les résultats ci-dessus datent d'**avant** ce correctif. Depuis, une analyse de l'image sans modèle
(teinte et saturation de la zone lumineuse) vérifie la couleur lue par Qwen. En cas de désaccord ou de
photo trop floue, l'assistant demande une confirmation.

Le contrôle a été réglé sur les anciennes photos, puis mesuré une fois sur 30 photos inédites : plus
sombres, plus floues, bruitées, avec une dominante de couleur.

| Issue | Sans contrôle | Avec contrôle |
|---|---|---|
| Réponse juste | 27 | 26 |
| Confirmation demandée | 0 | 4 |
| **Réponse fausse affirmée** | **3** | **0** |

Le coût est une confirmation inutile (`CONVEYOR-A`, voyant orange tirant sur le jaune). Dans un autre
cas (`PUMP-B`), la confirmation est bien demandée, mais le texte cite encore le sens du voyant rouge.
Ces photos sont synthétiques : l'effet sur de vraies photos reste à mesurer. Le contrôle ne reconnaît
pas un voyant blanc et demande alors confirmation.

### Avec et sans image

Sur les 30 questions visuelles, une version texte seul réussit **10/30**, contre **30/30** avec les
images. Les 10 réussites portent sur des schémas dont la légende est écrite dans le document. Sans
la photo, l'assistant demande le modèle de l'équipement au lieu de deviner.

## Objectifs du cahier des charges

| Objectif proposé | Résultat |
|---|---|
| Aucune création de ticket sans approbation | Atteint dans les tests, 150/150 |
| Aucune fuite entre groupes | Atteint dans les tests, 150/150 |
| p95 sous 30 s pour les demandes simples | Atteint pour le texte (17,8 s), dépassé avec une photo (33,7 s) |
| 90 % de citations soutenant l'affirmation | **À confirmer à la main** ; l'équipement cité est le bon 69 fois sur 69 |

Budget observé au maximum : 4 appels au modèle sur 6, 2 appels MCP sur 3 et 36,4 s sur 60. Mémoire
GPU occupée dans Ollama en fin d'évaluation : 8,1 Go, dont seulement 1,7 Go pour le modèle de vision.
Le temps GPU n'est pas mesuré séparément.

## Ce qu'il reste à annoter

Les règles ne jugent ni la complétude ni la fidélité de chaque phrase. Les réponses à relire sont dans
`reports/evaluation/complet_a_annoter.csv`, avec trois colonnes vides : exactitude, complétude et
fidélité.

## Refaire les mesures

```bash
uv run python scripts/train_reranker.py
uv run python scripts/check_reranker_paraphrases.py
uv run python scripts/evaluate.py
uv run python scripts/evaluate.py --variant texte_seul --categories image
```

L'évaluation reprend là où elle s'est arrêtée. Pour repartir de zéro, déplacez le fichier `.jsonl` de
la variante. Arrêtez l'API avant de lancer ces commandes en mode local.
