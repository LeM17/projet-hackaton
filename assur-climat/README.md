# ⛈️ AssurClimat — Prototype M2 MIAGE

Assurance climatique préventive : analyse le risque météo de votre adresse,
prédit la probabilité de sinistre (Naive Bayes), et génère des conseils IA personnalisés.

---

## 🚀 Démarrage en 3 étapes

### 1. Installer les dépendances
```bash
pip install -r requirements.txt
```

### 2. Configurer la clé API Claude
```bash
cp .env.example .env
# Éditez .env et ajoutez votre clé CLAUDE_API_KEY
# Obtenez une clé sur : https://console.anthropic.com
```
> **Sans clé API** : l'application fonctionne quand même avec des conseils par défaut.

### 3. Entraîner le modèle ML (une seule fois)
```bash
python ml/train_model.py
```

### 4. Lancer l'application
```bash
streamlit run app.py
```
→ Ouvrez http://localhost:8501

---

## 🗂️ Structure du projet

```
assur-climat/
├── app.py                      ← Interface Streamlit (point d'entrée)
├── modules/
│   ├── geo.py                  ← Géocodage (api-adresse.data.gouv.fr)
│   ├── meteo.py                ← Météo J+7 (Open-Meteo)
│   ├── risk_engine.py          ← Score de risque + Bayes + Gini
│   ├── claude_service.py       ← Conseils IA (Anthropic Claude)
│   └── premium.py              ← Calcul cotisation €/an
├── ml/
│   ├── train_model.py          ← Entraînement Naive Bayes
│   └── bayes_model.pkl         ← Modèle sauvegardé (généré)
├── data/
│   └── dataset_complet.csv     ← Dataset généré automatiquement
├── requirements.txt
└── .env.example
```

---

## 🧠 Méthodes ML utilisées

| Méthode | Rôle | Fichier |
|---|---|---|
| **Indice de Gini** | Mesure l'importance de chaque variable météo | `risk_engine.py`, `train_model.py` |
| **Naive Bayes (GaussianNB)** | Prédit la probabilité de sinistre | `train_model.py`, `risk_engine.py` |
| **Scoring composite** | Combine météo temps réel + données géo | `risk_engine.py` |

---

## 🌐 APIs utilisées (toutes gratuites)

| API | Usage | Clé requise |
|---|---|---|
| api-adresse.data.gouv.fr | Géocodage adresse → lat/lon | Non |
| Open-Meteo | Prévisions météo 7 jours | Non |
| Anthropic Claude | Conseils IA personnalisés | Oui (optionnel) |

---

## 👥 Répartition suggérée sur 2 jours

| Jour | Matin | Après-midi |
|---|---|---|
| J1 | Setup + `geo.py` + `meteo.py` | `risk_engine.py` + test APIs |
| J2 | `train_model.py` (ML) + `claude_service.py` | `app.py` (UI) + démo |
