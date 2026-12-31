# Fiche de limites

MAINTiDOC est un prototype étudiant. C'est une aide documentaire, pas un outil de diagnostic.

## Usages autorisés

- Chercher une consigne, une alarme ou une valeur dans les documents indexés.
- Comparer une photo de panneau ou de plaque avec la documentation.
- Consulter l'historique fictif et préparer un ticket à relire.

## Usages exclus

- Piloter ou régler une machine, contourner une sécurité.
- Décider seul d'une intervention ou confirmer un diagnostic.
- Traiter de vraies données personnelles ou de vrais documents confidentiels.

## Équipements couverts

Pompes `PUMP-A` à `PUMP-E` et convoyeurs `CONVEYOR-A` à `CONVEYOR-E`. Tous sont **fictifs** : leurs
valeurs ne s'appliquent à aucun matériel réel.

## Conditions d'utilisation

- Ouvrir la source citée avant d'agir.
- Respecter les procédures de sécurité du site et l'avis d'un technicien habilité.
- Relire le contenu exact du ticket avant de l'approuver.

## Limites connues

- **Corpus synthétique.** Les documents ont été générés par un script, avec une mise en page
  régulière. Les résultats seraient sans doute moins bons sur de vrais manuels.
- **Annotations.** Les exemples du reranker sont générés et contrôlés automatiquement. La relecture
  humaine de `data/reranker/relecture_100.csv` reste à faire.
- **Évaluation.** Les réponses sont jugées par des règles. L'exactitude, la complétude et la fidélité
  restent à annoter à la main.
- **Vision.** Sur des photos sombres ou floues, le modèle a lu rouge un voyant bleu, avec une réponse
  fausse mais affirmée. Un contrôle de couleur demande maintenant une confirmation dans ce cas : 0
  réponse fausse affirmée sur 30 photos de test, contre 3 sans lui. Ces photos sont synthétiques :
  vérifiez toujours la couleur et le modèle sur place.
- **Formulation.** Une demande d'historique très familière peut ne pas être reconnue. L'assistant
  s'abstient alors ; reformulez avec le mot « historique » et le numéro de l'équipement.
- **Injection.** Les tests réussis ne garantissent pas la résistance à toutes les attaques.
- **Chiffrement.** Les données locales ne sont pas chiffrées par l'application et l'API écoute en
  HTTP sur la machine. Un vrai déploiement demande HTTPS et un disque chiffré.
- **Reprise.** Les conversations et les approbations en attente sont en mémoire : elles sont perdues
  au redémarrage de l'API.
- **Charge.** Une seule demande est traitée à la fois.

## Conservation

Les photos envoyées sont réencodées sans leurs métadonnées, puis supprimées après 7 jours. Les
journaux d'accès et d'exécution sont supprimés après 90 jours. Le nettoyage a lieu au démarrage de
l'API.
