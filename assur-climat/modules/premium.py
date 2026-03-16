def calculer_cotisation(bien: str, score: int, proba_sinistre: float) -> dict:
    """
    Calcule la cotisation annuelle selon :
    - Le type de bien assuré
    - Le score de risque géo-météo (0-100)
    - La probabilité de sinistre prédite par le modèle Bayes
    """
    # Primes de base par type de bien (€/an)
    bases = {
        "Maison individuelle":  900,
        "Appartement":          450,
        "Véhicule":             350,
        "Local professionnel": 1200,
    }
    base = bases.get(bien, 600)

    # Coefficient selon le score de risque
    if score >= 65:
        coeff_geo = 1.85
    elif score >= 35:
        coeff_geo = 1.35
    else:
        coeff_geo = 1.0

    # Coefficient selon la probabilité Bayes
    if proba_sinistre >= 0.7:
        coeff_bayes = 1.40
    elif proba_sinistre >= 0.4:
        coeff_bayes = 1.20
    else:
        coeff_bayes = 1.0

    cotisation = round(base * coeff_geo * coeff_bayes, 2)
    cotisation_mensuelle = round(cotisation / 12, 2)

    return {
        "annuelle":   cotisation,
        "mensuelle":  cotisation_mensuelle,
        "base":       base,
        "coeff_geo":  coeff_geo,
        "coeff_bayes": coeff_bayes,
        "detail": (
            f"Base {bien} : {base}€ "
            f"× risque géo {coeff_geo} "
            f"× risque Bayes {coeff_bayes}"
        ),
    }
