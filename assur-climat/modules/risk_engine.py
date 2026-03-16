import os
import joblib
import numpy as np
import pandas as pd

MODEL_PATH = os.path.join(os.path.dirname(__file__), "../ml/bayes_model.pkl")

# Zones à risque par département (source : données CCR / Géorisques publiques)
ZONES_INONDABLES = {"02","06","11","13","14","17","30","31","33","34",
                    "38","40","44","47","59","62","66","69","76","83","84"}
ZONES_TEMPETE    = {"02","14","22","27","29","44","50","56","59","62","76","80","85"}
ZONES_GRELE      = {"01","03","09","12","15","19","23","31","32","38","42","43",
                    "46","47","48","63","64","65","81","82","87"}


def calculer_score_risque(meteo: dict, dept: str) -> dict:
    """
    Calcule un score de risque composite sur 100
    Combine les données météo temps réel et les facteurs géographiques
    """
    score = 0
    facteurs = []

    # --- Facteurs météo (60 pts max) ---
    if meteo["vent_max"] >= 100:
        score += 40; facteurs.append(f"Vent très violent ({meteo['vent_max']:.0f} km/h)")
    elif meteo["vent_max"] >= 80:
        score += 25; facteurs.append(f"Vent fort ({meteo['vent_max']:.0f} km/h)")
    elif meteo["vent_max"] >= 60:
        score += 10; facteurs.append(f"Vent modéré ({meteo['vent_max']:.0f} km/h)")

    if meteo["pluie_mm"] >= 80:
        score += 35; facteurs.append(f"Précipitations extrêmes ({meteo['pluie_mm']:.0f} mm)")
    elif meteo["pluie_mm"] >= 50:
        score += 20; facteurs.append(f"Fortes pluies ({meteo['pluie_mm']:.0f} mm)")
    elif meteo["pluie_mm"] >= 20:
        score += 8;  facteurs.append(f"Pluies modérées ({meteo['pluie_mm']:.0f} mm)")

    if meteo["proba_pluie"] >= 80:
        score += 10; facteurs.append(f"Probabilité pluie élevée ({meteo['proba_pluie']:.0f}%)")

    # --- Facteurs géographiques (40 pts max) ---
    dept_norm = dept.zfill(2)
    if dept_norm in ZONES_INONDABLES:
        score += 20; facteurs.append("Zone inondable officielle (Géorisques)")
    if dept_norm in ZONES_TEMPETE:
        score += 15; facteurs.append("Zone exposée aux tempêtes (CCR)")
    if dept_norm in ZONES_GRELE:
        score += 10; facteurs.append("Zone exposée à la grêle (CCR)")

    score = min(score, 100)

    if score >= 65:
        niveau = "ÉLEVÉ"
    elif score >= 35:
        niveau = "MOYEN"
    else:
        niveau = "FAIBLE"

    return {
        "score":    score,
        "niveau":   niveau,
        "facteurs": facteurs,
    }


def predire_sinistre_bayes(meteo: dict, dept: str) -> float:
    """
    Utilise le modèle Naive Bayes entraîné pour prédire
    la probabilité de sinistre sur le mois prochain.
    Retourne une probabilité entre 0 et 1.
    """
    if not os.path.exists(MODEL_PATH):
        # Si le modèle n'est pas encore entraîné, on retourne une estimation
        score = calculer_score_risque(meteo, dept)["score"]
        return round(score / 100 * 0.8, 2)

    try:
        model = joblib.load(MODEL_PATH)
        dept_norm = dept.zfill(2)
        features = pd.DataFrame([{
            "vent_max":       meteo["vent_max"],
            "pluie_mm":       meteo["pluie_mm"],
            "proba_pluie":    meteo["proba_pluie"],
            "zone_inondable": int(dept_norm in ZONES_INONDABLES),
            "zone_tempete":   int(dept_norm in ZONES_TEMPETE),
            "zone_grele":     int(dept_norm in ZONES_GRELE),
        }])
        proba = model.predict_proba(features)[0][1]
        return round(float(proba), 2)
    except Exception as e:
        print(f"Erreur prédiction Bayes : {e}")
        return 0.5


def calculer_gini(dept: str, meteo: dict) -> dict:
    """
    Calcule l'importance relative de chaque variable (proxy Gini)
    pour expliquer le score de risque à l'utilisateur.
    """
    dept_norm = dept.zfill(2)
    importances = {
        "Vitesse du vent":    min(meteo["vent_max"] / 120, 1.0),
        "Précipitations":     min(meteo["pluie_mm"] / 100, 1.0),
        "Zone géographique":  0.8 if (dept_norm in ZONES_INONDABLES or
                                       dept_norm in ZONES_TEMPETE) else 0.2,
        "Probabilité pluie":  meteo["proba_pluie"] / 100,
    }
    total = sum(importances.values()) or 1
    return {k: round(v / total * 100, 1) for k, v in importances.items()}
