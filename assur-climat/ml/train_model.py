"""
Script d'entraînement du modèle Naive Bayes
À lancer UNE SEULE FOIS avant de démarrer l'application :
    python ml/train_model.py

Ce script :
1. Charge les données historiques (météo + sinistres CatNat)
2. Calcule l'indice de Gini pour sélectionner les meilleures variables
3. Entraîne un classifieur Naive Bayes
4. Sauvegarde le modèle dans ml/bayes_model.pkl
"""

import os
import sys
import numpy as np
import pandas as pd
import joblib
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.preprocessing import LabelEncoder

# Chemins
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_DIR  = os.path.join(BASE_DIR, "../data")
MODEL_OUT = os.path.join(BASE_DIR, "bayes_model.pkl")


# ─── 1. Chargement ou génération des données ─────────────────────────────────

def charger_ou_generer_dataset() -> pd.DataFrame:
    """
    Tente de charger les CSV réels (Météo-France + CatNat).
    Si absents, génère un dataset synthétique réaliste pour la démo.
    """
    path = os.path.join(DATA_DIR, "dataset_complet.csv")
    if os.path.exists(path):
        print(f"[OK] Chargement dataset réel : {path}")
        return pd.read_csv(path)

    print("[INFO] Dataset réel absent → génération d'un dataset synthétique...")
    return _generer_dataset_synthetique()


def _generer_dataset_synthetique(n=2000) -> pd.DataFrame:
    """
    Génère un dataset synthétique réaliste basé sur les corrélations
    observées dans les données CatNat publiques françaises.
    """
    np.random.seed(42)

    vent_max      = np.random.exponential(30, n).clip(0, 150)
    pluie_mm      = np.random.exponential(15, n).clip(0, 120)
    proba_pluie   = np.random.uniform(0, 100, n)
    zone_inondable = np.random.binomial(1, 0.3, n)
    zone_tempete   = np.random.binomial(1, 0.25, n)
    zone_grele     = np.random.binomial(1, 0.2, n)

    # La variable cible (sinistre) dépend fortement des variables météo et géo
    prob_sinistre = (
        0.30 * (vent_max / 150) +
        0.25 * (pluie_mm / 120) +
        0.20 * zone_inondable +
        0.15 * zone_tempete +
        0.10 * zone_grele
    )
    sinistre = np.random.binomial(1, prob_sinistre.clip(0, 1))

    df = pd.DataFrame({
        "vent_max":       vent_max,
        "pluie_mm":       pluie_mm,
        "proba_pluie":    proba_pluie,
        "zone_inondable": zone_inondable,
        "zone_tempete":   zone_tempete,
        "zone_grele":     zone_grele,
        "sinistre":       sinistre,
    })

    # Sauvegarde pour réutilisation
    os.makedirs(DATA_DIR, exist_ok=True)
    df.to_csv(os.path.join(DATA_DIR, "dataset_complet.csv"), index=False)
    print(f"[OK] Dataset synthétique généré : {len(df)} lignes ({sinistre.sum()} sinistres)")
    return df


# ─── 2. Calcul de l'indice de Gini ───────────────────────────────────────────

def calculer_gini_variables(df: pd.DataFrame, features: list, target: str):
    """
    Calcule l'indice de Gini (2*AUC - 1) pour chaque variable.
    Permet de sélectionner les variables les plus discriminantes.
    """
    print("\n── Indice de Gini par variable ──────────────────")
    ginis = {}
    for col in features:
        try:
            auc = roc_auc_score(df[target], df[col])
            gini = round(2 * auc - 1, 4)
            ginis[col] = gini
            print(f"  {col:<22} Gini = {gini:.4f}  {'★' * int(abs(gini)*5)}")
        except Exception:
            ginis[col] = 0
    print("─────────────────────────────────────────────────\n")
    return ginis


# ─── 3. Entraînement du modèle ───────────────────────────────────────────────

def entrainer_modele(df: pd.DataFrame):
    features = ["vent_max", "pluie_mm", "proba_pluie",
                "zone_inondable", "zone_tempete", "zone_grele"]
    target   = "sinistre"

    # Calcul Gini avant entraînement
    calculer_gini_variables(df, features, target)

    X = df[features]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Entraînement Naive Bayes Gaussien
    model = GaussianNB()
    model.fit(X_train, y_train)

    # Évaluation
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    auc     = roc_auc_score(y_test, y_proba)
    gini    = round(2 * auc - 1, 4)

    print("── Évaluation du modèle ─────────────────────────")
    print(classification_report(y_test, y_pred, target_names=["Pas sinistre", "Sinistre"]))
    print(f"  AUC-ROC   : {auc:.4f}")
    print(f"  Gini model: {gini:.4f}")
    print("─────────────────────────────────────────────────\n")

    return model


# ─── 4. Sauvegarde ───────────────────────────────────────────────────────────

def main():
    print("=== Entraînement AssurClimat ML ===\n")
    df    = charger_ou_generer_dataset()
    model = entrainer_modele(df)
    joblib.dump(model, MODEL_OUT)
    print(f"[OK] Modèle sauvegardé → {MODEL_OUT}")
    print("\nVous pouvez maintenant lancer : streamlit run app.py")


if __name__ == "__main__":
    main()
