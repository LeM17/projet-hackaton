import os
import anthropic
from dotenv import load_dotenv

load_dotenv()


def get_conseils_ia(
    adresse: str,
    bien: str,
    niveau: str,
    evenement: str,
    score: int,
    meteo: dict,
) -> dict:
    """
    Appelle l'API Claude pour générer des conseils de prévention
    personnalisés selon le profil de risque de l'assuré.
    Retourne un dict { alerte, actions, intervention }
    """
    api_key = os.getenv("CLAUDE_API_KEY")
    if not api_key:
        return _conseils_fallback(niveau, evenement)

    try:
        client = anthropic.Anthropic(api_key=api_key)

        prompt = f"""Tu es un expert en prévention des risques climatiques pour une compagnie d'assurance française.

Profil de l'assuré :
- Adresse : {adresse}
- Type de bien assuré : {bien}
- Niveau de risque détecté : {niveau} (score : {score}/100)
- Événement météo prévu : {evenement}
- Vent maximum prévu : {meteo['vent_max']:.0f} km/h
- Précipitations prévues : {meteo['pluie_mm']:.0f} mm
- Date de l'événement : {meteo['date']}

Génère une réponse JSON structurée UNIQUEMENT, sans texte avant ou après, avec exactement ces 3 clés :
{{
  "alerte": "Message d'alerte court et percutant (2 phrases max, ton professionnel)",
  "actions": ["action 1 concrète", "action 2 concrète", "action 3 concrète"],
  "intervention": "Description d'une intervention technicien si risque ÉLEVÉ, sinon null"
}}

Les actions doivent être spécifiques au type de bien ({bien}) et à l'événement ({evenement}).
"""

        message = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=800,
            messages=[{"role": "user", "content": prompt}],
        )

        import json
        text = message.content[0].text.strip()
        # Nettoyage au cas où Claude ajoute des backticks
        text = text.replace("```json", "").replace("```", "").strip()
        return json.loads(text)

    except Exception as e:
        print(f"Erreur API Claude : {e}")
        return _conseils_fallback(niveau, evenement)


def _conseils_fallback(niveau: str, evenement: str) -> dict:
    """
    Conseils par défaut si l'API Claude est indisponible
    """
    conseils_base = {
        "tempete": {
            "alerte": "Une tempête est prévue dans les prochaines 48h. Prenez les précautions nécessaires.",
            "actions": [
                "Rentrez vos meubles de jardin et objets susceptibles d'être emportés",
                "Vérifiez la solidité de votre toiture et fermez les volets",
                "Garez votre véhicule dans un endroit abrité ou un parking couvert",
            ],
            "intervention": "Pose de protections de toiture temporaires disponible sous 24h" if niveau == "ÉLEVÉ" else None,
        },
        "inondation": {
            "alerte": "Des risques d'inondation sont détectés dans votre zone. Anticipez dès maintenant.",
            "actions": [
                "Surélévez vos équipements électriques et objets de valeur",
                "Préparez un kit d'urgence (papiers, médicaments, eau)",
                "Identifiez les accès à votre logement et les sorties de secours",
            ],
            "intervention": "Installation de batardeaux anti-inondation disponible sous 12h" if niveau == "ÉLEVÉ" else None,
        },
        "grele": {
            "alerte": "Des risques de grêle sont prévus dans votre secteur.",
            "actions": [
                "Mettez votre véhicule à l'abri dans un garage ou parking couvert",
                "Protégez vos cultures et équipements extérieurs",
                "Vérifiez l'état de vos gouttières et évacuations",
            ],
            "intervention": "Filets de protection anti-grêle pour véhicules disponibles" if niveau == "ÉLEVÉ" else None,
        },
        "normal": {
            "alerte": "Aucun événement météo majeur prévu dans votre zone. Restez vigilant.",
            "actions": [
                "Effectuez un contrôle préventif de votre toiture",
                "Vérifiez le bon fonctionnement de vos systèmes d'évacuation des eaux",
                "Gardez vos documents d'assurance accessibles",
            ],
            "intervention": None,
        },
    }
    return conseils_base.get(evenement, conseils_base["normal"])
