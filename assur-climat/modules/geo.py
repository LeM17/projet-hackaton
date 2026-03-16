import requests

def geocode_address(address: str) -> dict:
    """
    Convertit une adresse texte en coordonnées GPS + département
    via l'API officielle adresse.data.gouv.fr (gratuite, sans clé)
    Retourne: { lat, lon, dept, city, label } ou None si échec
    """
    try:
        response = requests.get(
            "https://api-adresse.data.gouv.fr/search/",
            params={"q": address, "limit": 1},
            timeout=5
        )
        response.raise_for_status()
        data = response.json()

        if not data["features"]:
            return None

        feature = data["features"][0]
        coords = feature["geometry"]["coordinates"]
        props = feature["properties"]

        # Le contexte contient "75, Paris, Île-de-France" → on prend les 2 premiers chars
        context = props.get("context", "")
        dept = context.split(",")[0].strip().zfill(2)

        return {
            "lat": coords[1],
            "lon": coords[0],
            "dept": dept,
            "city": props.get("city", ""),
            "label": props.get("label", address),
        }

    except Exception as e:
        print(f"Erreur géocodage : {e}")
        return None
