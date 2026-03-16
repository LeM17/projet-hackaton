"""
AssurClimat — Application principale Streamlit
Lancer avec : streamlit run app.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
import plotly.graph_objects as go
import pandas as pd
from dotenv import load_dotenv

from modules.geo            import geocode_address
from modules.meteo          import get_forecast, detecter_evenement
from modules.risk_engine    import calculer_score_risque, predire_sinistre_bayes, calculer_gini
from modules.claude_service import get_conseils_ia
from modules.premium        import calculer_cotisation

load_dotenv()

# ─── Configuration page ───────────────────────────────────────────────────────

st.set_page_config(
    page_title="AssurClimat",
    page_icon="⛈️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─── CSS personnalisé ─────────────────────────────────────────────────────────

st.markdown("""
<style>
    .risk-card {
        padding: 1.5rem;
        border-radius: 12px;
        margin: 0.5rem 0;
        text-align: center;
    }
    .risk-eleve   { background-color: #fde8e8; border: 2px solid #e53e3e; }
    .risk-moyen   { background-color: #fef3cd; border: 2px solid #d97706; }
    .risk-faible  { background-color: #d1fae5; border: 2px solid #059669; }
    .conseil-box  {
        background-color: #f0f4ff;
        border-left: 4px solid #4f46e5;
        padding: 1rem 1.2rem;
        border-radius: 0 8px 8px 0;
        margin: 0.5rem 0;
    }
    .metric-label { font-size: 0.85rem; color: #6b7280; }
    .section-title { font-size: 1.1rem; font-weight: 600; margin: 1rem 0 0.5rem; }
</style>
""", unsafe_allow_html=True)


# ─── En-tête ──────────────────────────────────────────────────────────────────

st.title("⛈️ AssurClimat")
st.markdown("**Assurance climatique préventive** — Analysez votre risque avant la catastrophe")
st.divider()


# ─── Formulaire de saisie ─────────────────────────────────────────────────────

col1, col2, col3 = st.columns([3, 2, 1])

with col1:
    adresse = st.text_input(
        "📍 Adresse complète",
        placeholder="Ex : 12 rue de Rivoli, Paris",
        help="Entrez votre adresse pour analyser votre exposition au risque climatique"
    )

with col2:
    bien = st.selectbox(
        "🏠 Type de bien assuré",
        ["Maison individuelle", "Appartement", "Véhicule", "Local professionnel"],
    )

with col3:
    st.markdown("<div style='margin-top:28px'>", unsafe_allow_html=True)
    analyser = st.button("🔍 Analyser", type="primary", use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)


# ─── Analyse ──────────────────────────────────────────────────────────────────

if analyser and adresse:

    with st.spinner("Géolocalisation de votre adresse..."):
        geo = geocode_address(adresse)

    if not geo:
        st.error("❌ Adresse introuvable. Vérifiez l'orthographe et réessayez.")
        st.stop()

    with st.spinner("Récupération des données météo (Open-Meteo)..."):
        meteo = get_forecast(geo["lat"], geo["lon"])

    if not meteo:
        st.error("❌ Impossible de récupérer les données météo. Vérifiez votre connexion.")
        st.stop()

    # Calculs
    evenement       = detecter_evenement(meteo)
    risque          = calculer_score_risque(meteo, geo["dept"])
    proba_sinistre  = predire_sinistre_bayes(meteo, geo["dept"])
    gini_vars       = calculer_gini(geo["dept"], meteo)
    cotisation      = calculer_cotisation(bien, risque["score"], proba_sinistre)

    with st.spinner("Génération des conseils par l'IA..."):
        conseils = get_conseils_ia(
            adresse=geo["label"],
            bien=bien,
            niveau=risque["niveau"],
            evenement=evenement,
            score=risque["score"],
            meteo=meteo,
        )

    # ─── Résultats ─────────────────────────────────────────────────────────────

    st.divider()
    st.markdown(f"### 📍 Analyse pour : *{geo['label']}* — Département **{geo['dept']}**")

    # Ligne 1 : Score + Jauge + Probabilité
    col_score, col_jauge, col_proba = st.columns([1, 2, 1])

    with col_score:
        couleur_css = {
            "ÉLEVÉ": "risk-eleve",
            "MOYEN": "risk-moyen",
            "FAIBLE": "risk-faible",
        }[risque["niveau"]]

        icone = {"ÉLEVÉ": "🔴", "MOYEN": "🟠", "FAIBLE": "🟢"}[risque["niveau"]]
        st.markdown(f"""
        <div class="risk-card {couleur_css}">
            <div style="font-size:2.5rem">{icone}</div>
            <div style="font-size:1.8rem; font-weight:bold">{risque['score']}/100</div>
            <div style="font-size:1rem; font-weight:600">Risque {risque['niveau']}</div>
        </div>
        """, unsafe_allow_html=True)

    with col_jauge:
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=risque["score"],
            title={"text": "Score de risque climatique"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar":  {"color": "#e53e3e" if risque["score"] >= 65 else
                                  "#d97706" if risque["score"] >= 35 else "#059669"},
                "steps": [
                    {"range": [0,  35], "color": "#d1fae5"},
                    {"range": [35, 65], "color": "#fef3cd"},
                    {"range": [65,100], "color": "#fde8e8"},
                ],
                "threshold": {
                    "line": {"color": "red", "width": 3},
                    "thickness": 0.75,
                    "value": risque["score"],
                },
            },
        ))
        fig.update_layout(height=250, margin=dict(t=40, b=10, l=20, r=20))
        st.plotly_chart(fig, use_container_width=True)

    with col_proba:
        st.metric(
            label="Probabilité sinistre (Bayes)",
            value=f"{proba_sinistre*100:.0f}%",
            delta="Risque élevé" if proba_sinistre >= 0.6 else "Risque modéré" if proba_sinistre >= 0.35 else "Risque faible",
            delta_color="inverse",
        )
        st.metric(
            label="Événement détecté",
            value=evenement.capitalize(),
        )
        st.metric(
            label="Date prévue",
            value=meteo["date"],
        )

    # Ligne 2 : Données météo
    st.markdown('<div class="section-title">🌡️ Conditions météo prévues</div>', unsafe_allow_html=True)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("💨 Vent max", f"{meteo['vent_max']:.0f} km/h",
              "⚠️ Tempête" if meteo["vent_max"] >= 80 else None)
    m2.metric("🌧️ Précipitations", f"{meteo['pluie_mm']:.0f} mm",
              "⚠️ Fortes pluies" if meteo["pluie_mm"] >= 50 else None)
    m3.metric("☁️ Proba pluie", f"{meteo['proba_pluie']:.0f}%")
    m4.metric("🌡️ Temp. max", f"{meteo['temp_max']:.0f}°C")

    # Ligne 3 : Facteurs de risque + Gini
    col_facteurs, col_gini = st.columns(2)

    with col_facteurs:
        st.markdown('<div class="section-title">⚠️ Facteurs de risque identifiés</div>', unsafe_allow_html=True)
        for f in risque["facteurs"]:
            st.markdown(f"- {f}")
        if not risque["facteurs"]:
            st.success("Aucun facteur de risque majeur détecté.")

    with col_gini:
        st.markdown('<div class="section-title">📊 Importance des variables (Gini)</div>', unsafe_allow_html=True)
        gini_df = pd.DataFrame(
            list(gini_vars.items()),
            columns=["Variable", "Importance (%)"]
        ).sort_values("Importance (%)", ascending=True)

        fig_gini = go.Figure(go.Bar(
            x=gini_df["Importance (%)"],
            y=gini_df["Variable"],
            orientation="h",
            marker_color=["#4f46e5"] * len(gini_df),
        ))
        fig_gini.update_layout(
            height=200,
            margin=dict(t=10, b=10, l=10, r=20),
            xaxis_title="Contribution (%)",
        )
        st.plotly_chart(fig_gini, use_container_width=True)

    # Ligne 4 : Conseils IA
    st.divider()
    st.markdown("### 🤖 Recommandations personnalisées")

    if conseils.get("alerte"):
        st.warning(f"**Alerte** : {conseils['alerte']}")

    col_actions, col_inter = st.columns([2, 1])

    with col_actions:
        st.markdown('<div class="section-title">✅ Actions préventives recommandées</div>', unsafe_allow_html=True)
        for i, action in enumerate(conseils.get("actions", []), 1):
            st.markdown(f"""
            <div class="conseil-box">
                <strong>Action {i}</strong> — {action}
            </div>
            """, unsafe_allow_html=True)

    with col_inter:
        if conseils.get("intervention"):
            st.markdown('<div class="section-title">🔧 Intervention disponible</div>', unsafe_allow_html=True)
            st.info(f"🛠️ **Technicien disponible**\n\n{conseils['intervention']}")
            if st.button("📞 Demander une intervention", type="secondary"):
                st.success("✅ Demande envoyée ! Un technicien vous contactera sous 2h.")
        else:
            st.markdown('<div class="section-title">🔧 Intervention</div>', unsafe_allow_html=True)
            st.success("✅ Aucune intervention urgente nécessaire pour ce niveau de risque.")

    # Ligne 5 : Cotisation
    st.divider()
    st.markdown("### 💶 Votre cotisation estimée")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("💰 Cotisation annuelle",  f"{cotisation['annuelle']} €")
    c2.metric("📅 Mensualité",           f"{cotisation['mensuelle']} €")
    c3.metric("📌 Prime de base",        f"{cotisation['base']} €")
    c4.metric("📈 Coefficient risque",   f"×{cotisation['coeff_geo']}")

    with st.expander("📋 Détail du calcul de cotisation"):
        st.code(cotisation["detail"])
        st.markdown("""
        **Méthodologie :**
        - Prime de base : tarif standard par type de bien
        - Coefficient géographique : calculé à partir du score de risque
        - Coefficient Bayes : ajustement selon la probabilité de sinistre prédite
        """)

elif analyser and not adresse:
    st.warning("⚠️ Veuillez saisir une adresse avant de lancer l'analyse.")


# ─── Pied de page ─────────────────────────────────────────────────────────────

st.divider()
st.markdown(
    "<div style='text-align:center; color:#9ca3af; font-size:0.8rem'>"
    "AssurClimat — Prototype M2 MIAGE · Données : Open-Meteo, api-adresse.data.gouv.fr, "
    "Géorisques, CCR · IA : Anthropic Claude"
    "</div>",
    unsafe_allow_html=True
)
