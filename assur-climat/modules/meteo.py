import requests

# Seuils officiels pour qualifier les événements météo
SEUILS = {
    "tempete":     {"vent": 80},    # km/h
    "forte_pluie": {"pluie": 50},   # mm/24h
    "grele":       {"pluie": 20, "temp_max": 25},  # conditions propices
}

def get_forecast(lat: float, lon: float) -> dict:
    """
    Récupère les prévisions météo à 7 jours via Open-Meteo
    Gratuit, sans clé API, basé sur les modèles ECMWF/ARPEGE
    Retourne un dict avec les données du pire jour prévu
    """
    try:
        response = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "daily": [
                    "windspeed_10m_max",
                    "precipitation_sum",
                    "precipitation_probability_max",
                    "temperature_2m_max",
                    "weathercode",
                ],
                "forecast_days": 7,
                "timezone": "Europe/Paris",
            },
            timeout=5
        )
        response.raise_for_status()
        data = response.json()["daily"]

        # On cherche le jour le plus à risque sur les 7 jours
        jours = list(zip(
            data["time"],
            data["windspeed_10m_max"],
            data["precipitation_sum"],
            data["precipitation_probability_max"],
            data["temperature_2m_max"],
            data["weathercode"],
        ))

        # Score simple pour trouver le pire jour
        pire_jour = max(jours, key=lambda j: (j[1] or 0) * 0.5 + (j[2] or 0) * 0.5)

        return {
            "date":           pire_jour[0],
            "vent_max":       pire_jour[1] or 0,
            "pluie_mm":       pire_jour[2] or 0,
            "proba_pluie":    pire_jour[3] or 0,
            "temp_max":       pire_jour[4] or 0,
            "weathercode":    pire_jour[5] or 0,
            "jours_prevision": data,  # données brutes pour graphiques
        }

    except Exception as e:
        print(f"Erreur météo : {e}")
        return None


def detecter_evenement(meteo: dict) -> str:
    """
    Retourne le type d'événement météo détecté selon les seuils
    """
    if meteo["vent_max"] >= SEUILS["tempete"]["vent"]:
        return "tempete"
    if meteo["pluie_mm"] >= SEUILS["forte_pluie"]["pluie"]:
        return "inondation"
    if meteo["pluie_mm"] >= SEUILS["grele"]["pluie"] and meteo["temp_max"] >= SEUILS["grele"]["temp_max"]:
        return "grele"
    return "normal"
