import os

# Évite que l'import de la configuration génère un secret dans data/ pendant les tests.
os.environ.setdefault("MAINTENANCE_APPROVAL_SECRET", "secret-reserve-aux-tests")
