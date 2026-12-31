"""Faits techniques fictifs du corpus : chaque modèle reçoit un tirage reproductible.

Un même voyant ou code d'alarme a volontairement un sens différent selon l'équipement : c'est la
difficulté principale de la recherche documentaire et du reranker.
"""

from __future__ import annotations

import random
import zlib

SEED = 2026
SIGNALS = [
    "voyant orange fixe",
    "voyant orange clignotant",
    "voyant rouge fixe",
    "voyant rouge clignotant",
    "voyant bleu fixe",
    "voyant blanc clignotant",
]
ALARM_CODES = ["E-10", "E-12", "E-20", "E-31", "E-42", "E-55", "E-70"]

MODELS = {
    "PUMP-A": ("pompe", "Pompe centrifuge de refroidissement PUMP-A", ["PUMP-A-001", "PUMP-A-002"]),
    "PUMP-B": ("pompe", "Pompe doseuse à membrane PUMP-B", ["PUMP-B-003"]),
    "PUMP-C": ("pompe", "Pompe immergée de relevage PUMP-C", ["PUMP-C-007"]),
    "PUMP-D": ("pompe", "Pompe à vide à palettes PUMP-D", ["PUMP-D-011"]),
    "PUMP-E": ("pompe", "Pompe à engrenages pour huile PUMP-E", ["PUMP-E-020"]),
    "CONVEYOR-A": ("convoyeur", "Convoyeur à bande légère CONVEYOR-A", ["CONVEYOR-A-005"]),
    "CONVEYOR-B": ("convoyeur", "Convoyeur à bande lourde CONVEYOR-B", ["CONVEYOR-B-014"]),
    "CONVEYOR-C": ("convoyeur", "Convoyeur à rouleaux motorisés CONVEYOR-C", ["CONVEYOR-C-021"]),
    "CONVEYOR-D": ("convoyeur", "Convoyeur à vis sans fin CONVEYOR-D", ["CONVEYOR-D-030"]),
    "CONVEYOR-E": ("convoyeur", "Convoyeur aérien à chaîne CONVEYOR-E", ["CONVEYOR-E-042"]),
}

# (signification, action à effectuer)
SIGNAL_MEANINGS = {
    "pompe": [
        ("température moteur élevée", "nettoyer les ailettes et contrôler la ventilation"),
        ("niveau de liquide trop bas", "vérifier le niveau du réservoir d'alimentation"),
        ("filtre d'aspiration encrassé", "remplacer la cartouche du filtre"),
        ("fuite détectée à la garniture mécanique", "consigner la pompe et inspecter la garniture"),
        ("surpression au refoulement", "contrôler l'ouverture de la vanne de refoulement"),
        ("marche à sec détectée", "arrêter la pompe et réamorcer le circuit"),
        ("vibrations anormales du palier", "mesurer les vibrations et contrôler l'alignement"),
        ("maintenance préventive à échéance", "planifier l'entretien périodique"),
        ("pilotage à distance actif", "vérifier la supervision avant toute intervention"),
        ("défaut du capteur de débit", "contrôler le câblage du capteur de débit"),
    ],
    "convoyeur": [
        ("bande ou chaîne détendue", "régler la tension selon la procédure"),
        ("bourrage en zone de transfert", "consigner le convoyeur et dégager les produits"),
        ("arrêt d'urgence enclenché", "identifier la cause puis réarmer le bouton"),
        ("capot de protection ouvert", "refermer le capot et contrôler l'interrupteur"),
        ("surcharge du moteur d'entraînement", "réduire la charge et mesurer l'intensité"),
        ("défaut d'alignement latéral", "recentrer l'élément transporteur"),
        ("température du réducteur élevée", "contrôler le niveau d'huile du réducteur"),
        ("mode manuel sélectionné", "repasser en mode automatique après contrôle"),
        ("graissage à échéance", "effectuer le graissage des paliers"),
        ("défaut du capteur de fin de course", "nettoyer et tester le capteur de fin de course"),
    ],
}

ALARM_MEANINGS = {
    "pompe": [
        ("court-circuit de la sonde de température", "remplacer la sonde de température"),
        ("débit inférieur au seuil minimal", "rechercher une obstruction dans l'aspiration"),
        ("phase d'alimentation manquante", "faire contrôler l'alimentation par un électricien"),
        ("clapet anti-retour bloqué", "démonter et nettoyer le clapet anti-retour"),
        ("perte de communication avec l'automate", "vérifier le câble de communication"),
        ("intensité moteur excessive", "mesurer l'intensité et contrôler la roue"),
        ("cavitation détectée", "augmenter la pression disponible à l'aspiration"),
        ("joint d'étanchéité usé", "remplacer le joint d'étanchéité"),
        ("huile de lubrification dégradée", "vidanger puis remplacer l'huile"),
        ("démarrages trop fréquents", "allonger la temporisation entre deux démarrages"),
        ("tension d'alimentation instable", "mesurer la tension aux bornes du coffret"),
        ("vanne d'aspiration fermée", "ouvrir la vanne d'aspiration"),
    ],
    "convoyeur": [
        ("glissement de l'entraînement", "contrôler l'usure du tambour ou du pignon"),
        ("cellule photoélectrique masquée", "nettoyer la cellule photoélectrique"),
        ("frein moteur non desserré", "contrôler l'alimentation du frein"),
        ("rupture d'un maillon ou d'une agrafe", "arrêter la ligne et remplacer la pièce rompue"),
        ("variateur en défaut thermique", "nettoyer le ventilateur du variateur"),
        ("vitesse hors tolérance", "recalibrer la consigne de vitesse"),
        ("palier de tête en surchauffe", "graisser ou remplacer le palier de tête"),
        ("perte du signal de l'encodeur", "resserrer le connecteur de l'encodeur"),
        ("accumulation de produits en sortie", "libérer la zone d'évacuation"),
        ("tapis ou élément porteur déchiré", "remplacer la section endommagée"),
        ("câble d'arrêt d'urgence distendu", "retendre le câble d'arrêt d'urgence"),
        ("niveau d'huile du réducteur insuffisant", "compléter l'huile du réducteur"),
    ],
}

SPECS = {
    "pompe": [
        ("débit nominal", "m³/h", (4, 180)),
        ("pression maximale de service", "bar", (3, 25)),
        ("puissance du moteur", "kW", (1, 45)),
        ("température maximale du fluide", "°C", (40, 140)),
        ("vitesse de rotation nominale", "tr/min", (720, 2950)),
        ("niveau sonore à un mètre", "dB(A)", (58, 86)),
        ("masse à vide", "kg", (35, 640)),
        ("couple de serrage des boulons du corps", "N·m", (18, 120)),
        ("seuil de vibration admissible", "µm", (25, 95)),
    ],
    "convoyeur": [
        ("vitesse nominale de transport", "m/min", (6, 95)),
        ("charge maximale par mètre", "kg/m", (15, 320)),
        ("puissance du motoréducteur", "kW", (1, 37)),
        ("longueur maximale d'un tronçon", "m", (4, 60)),
        ("tension de réglage de l'entraînement", "N", (180, 2400)),
        ("niveau sonore à un mètre", "dB(A)", (58, 86)),
        ("inclinaison maximale", "degrés", (3, 38)),
        ("couple de serrage des paliers", "N·m", (18, 120)),
        ("jeu latéral admissible", "mm", (2, 28)),
    ],
}

TASKS = {
    "pompe": [
        "contrôle de la garniture mécanique",
        "remplacement du filtre d'aspiration",
        "graissage des roulements",
        "vérification de l'alignement moteur-pompe",
        "étalonnage du capteur de pression",
        "vidange du carter",
        "nettoyage des ailettes du moteur",
        "essai de la soupape de sécurité",
    ],
    "convoyeur": [
        "contrôle de la tension d'entraînement",
        "graissage des paliers",
        "essai des arrêts d'urgence",
        "contrôle de l'usure des éléments porteurs",
        "nettoyage des cellules photoélectriques",
        "vidange du réducteur",
        "vérification des capots de protection",
        "contrôle de l'alignement",
    ],
}

SYMPTOMS = {
    "pompe": (
        [
            "la pompe démarre puis s'arrête après quelques secondes",
            "le débit chute progressivement",
            "la pompe émet un claquement régulier",
            "le moteur ronfle sans tourner",
            "la pression oscille en continu",
            "du liquide s'écoule sous le socle",
        ],
        [
            "un condensateur de démarrage affaibli",
            "une entrée d'air sur la conduite d'aspiration",
            "une roue partiellement colmatée",
            "un accouplement élastique usé",
            "un purgeur d'air bloqué",
            "un joint torique pincé au montage",
            "une vanne de dérivation mal réglée",
            "un roulement côté commande endommagé",
        ],
    ),
    "convoyeur": (
        [
            "le convoyeur s'arrête sans message d'alarme",
            "les produits se mettent en travers",
            "un grincement apparaît au démarrage",
            "la vitesse varie sous charge",
            "l'élément porteur dévie d'un côté",
            "le moteur chauffe à vide",
        ],
        [
            "un rouleau de retour grippé",
            "un guide latéral desserré",
            "une lubrification insuffisante de l'entraînement",
            "un paramètre de rampe trop court",
            "un châssis hors niveau",
            "un frein qui reste partiellement serré",
            "un connecteur de sécurité oxydé",
            "un racleur trop appuyé",
        ],
    ),
}

PARTS = {
    "pompe": ["garniture mécanique", "filtre d'aspiration", "roulement avant", "joint torique",
              "sonde de température"],
    "convoyeur": ["capteur de fin de course", "palier de tête", "courroie d'entraînement",
                  "cellule photoélectrique", "bouton d'arrêt d'urgence"],
}  # fmt: skip

# Cohérence avec l'historique du serveur MCP (data/maintenance_seed.json).
FIXED_SIGNALS = {("PUMP-A", "voyant orange fixe"): 0, ("CONVEYOR-B", "voyant orange fixe"): 0}


def build_facts() -> list[dict]:
    """Une ligne par fait : question possible, valeur attendue et document porteur."""
    facts: list[dict] = []
    used_signals: dict[tuple[str, str], set[int]] = {}
    for model, (family, _title, _ids) in MODELS.items():
        rng = random.Random(SEED + zlib.crc32(model.encode()))

        def add(kind: str, subject: str, value: str, action: str = "", model=model, family=family):
            facts.append(
                {
                    "id": f"{model}:{kind}:{len(facts):04d}",
                    "model": model,
                    "family": family,
                    "kind": kind,
                    "subject": subject,
                    "value": value,
                    "action": action,
                }
            )

        available = list(range(len(SIGNAL_MEANINGS[family])))
        rng.shuffle(available)
        for signal in SIGNALS:
            taken = used_signals.setdefault((family, signal), set())
            fixed = FIXED_SIGNALS.get((model, signal))
            if fixed is None:
                reserved = {i for (m, _s), i in FIXED_SIGNALS.items() if m == model}
                fixed = next(i for i in available if i not in taken and i not in reserved)
            available.remove(fixed)
            taken.add(fixed)
            add("voyant", signal, *SIGNAL_MEANINGS[family][fixed])
        for code, meaning in zip(
            ALARM_CODES, rng.sample(ALARM_MEANINGS[family], len(ALARM_CODES)), strict=True
        ):
            add("alarme", code, *meaning)
        for name, unit, (low, high) in SPECS[family]:
            add("caracteristique", name, f"{rng.randint(low, high)} {unit}")
        for task in TASKS[family]:
            add("intervalle", task, f"{rng.randrange(150, 6000, 50)} heures")
        symptoms, causes = SYMPTOMS[family]
        for symptom, cause in zip(symptoms, rng.sample(causes, len(symptoms)), strict=True):
            add("symptome", symptom, cause)
        for index, part in enumerate(PARTS[family], start=1):
            add("piece", part, f"{model[0]}{model[-1]}-{rng.randint(1000, 9999)}-{index}")
    return facts
