# -*- coding: utf-8 -*-
"""Une seule application pour les deux modèles du projet.

Onglet CNN : quatre paysages EuroSAT reconnus par le CNN de base ou par le
transfert learning MobileNetV2, avec le refus des photos hors domaine.
Onglet LSTM : le cours de Boeing sur 20 séances, l'historique des prévisions
confronté aux cours réels de Yahoo Finance, les métriques, les analyses et
les fichiers sauvegardés.

Les deux projets gardent leurs dossiers d'origine :
    CNN EuroSAT/
    cout d'action de Boeing LSTM/

Lancement, depuis la racine du projet :
    streamlit run app_streamlit.py
"""
import importlib.util
import io
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

# Doit être le premier appel Streamlit du script.
st.set_page_config(page_title="Lire un paysage, lire un cours de Bourse", layout="wide")

ICI = os.path.dirname(os.path.abspath(__file__))
DOSSIER_CNN = os.path.join(ICI, "CNN EuroSAT")
DOSSIER_LSTM = os.path.join(ICI, "cout d'action de Boeing LSTM")
SORTIES_CNN = os.path.join(DOSSIER_CNN, "outputs")
SORTIES_LSTM = os.path.join(DOSSIER_LSTM, "outputs")
MODELES_LSTM = os.path.join(DOSSIER_LSTM, "models")
EPS = 1e-6

sys.path.insert(0, os.path.join(DOSSIER_LSTM, "src"))

from boeing_lstm.data import clean_ohlcv, load_ohlcv_csv
from boeing_lstm.dataset import RobustScalerNP, last_window
from boeing_lstm.features import FEATURE_COLUMNS, add_features
from boeing_lstm.model import build_model
from boeing_lstm.predict import build_forecast_frame, ensemble_cumulative_returns

CLASSES_FR = ["Cultures annuelles", "Forêt", "Végétation herbacée", "Autoroute"]
CLASSES_EN = ["AnnualCrop", "Forest", "HerbaceousVegetation", "Highway"]
NOMS_HORS_DOMAINE = {
    "beach": "une plage",
    "buildings": "des bâtiments",
    "harbor": "un port",
    "parkinglot": "un parking",
    "river": "une rivière",
    "runway": "une piste d'aéroport",
}
MODELES_CNN = {
    "Transfert learning (MobileNetV2)": "transfert_pytorch",
    "CNN de base": "baseline_pytorch",
}


# =====================================================================
# Outils communs
# =====================================================================
def tableau_markdown(lignes):
    """Un tableau en texte, sans dépendance à pyarrow."""
    if not lignes:
        return ""
    colonnes = list(lignes[0].keys())

    def formatage(valeur):
        if isinstance(valeur, float):
            return f"{valeur:.3f}"
        return str(valeur).replace("|", "/")

    entete = "| " + " | ".join(colonnes) + " |"
    separation = "| " + " | ".join("---" for _ in colonnes) + " |"
    corps = [
        "| " + " | ".join(formatage(ligne[colonne]) for colonne in colonnes) + " |"
        for ligne in lignes
    ]
    return "\n".join([entete, separation] + corps)


def figure_matplotlib(figure):
    st.pyplot(figure, clear_figure=True)
    plt.close(figure)


# =====================================================================
# Onglet CNN : EuroSAT
# =====================================================================
def dossier_modele_cnn(nom_visible):
    return os.path.join(SORTIES_CNN, MODELES_CNN[nom_visible])


@st.cache_resource(show_spinner="Chargement du modèle CNN")
def charger_modele_cnn(dossier, nom_module):
    """Je relis modele_pytorch.py du dossier et je mets les poids dedans."""
    import torch
    from safetensors.torch import load_file

    chemin_definition = os.path.join(dossier, "modele_pytorch.py")
    spec = importlib.util.spec_from_file_location(nom_module, chemin_definition)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    modele = module.construire_modele()
    modele.load_state_dict(load_file(os.path.join(dossier, "model.safetensors")))
    modele.eval()
    return modele


@st.cache_resource(show_spinner="Chargement des seuils de refus")
def charger_ood_cnn(chemin_npz):
    z = np.load(chemin_npz)
    return {
        "centroides": z["centroides"].astype(np.float64),
        "precision": z["precision"].astype(np.float64),
        "seuil_maha": float(z["seuil_distance_mahalanobis"]),
        "seuil_confiance": float(z["seuil_confiance"]),
    }


def charger_metadata_cnn(dossier):
    with open(os.path.join(dossier, "metadata.json"), encoding="utf-8") as f:
        return json.load(f)


def en_carre(image_pil, taille):
    """Je mets la photo au carré sans l'étirer : les bords sont complétés par symétrie."""
    im = np.asarray(image_pil.convert("RGB"))
    hauteur, largeur = im.shape[:2]
    echelle = min(taille / largeur, taille / hauteur)
    nl, nh = max(1, round(largeur * echelle)), max(1, round(hauteur * echelle))
    resampling = getattr(Image, "Resampling", Image)
    image = Image.fromarray(im).resize((nl, nh), resampling.BILINEAR)
    im = np.asarray(image)
    haut, gauche = (taille - nh) // 2, (taille - nl) // 2
    im = np.pad(
        im,
        ((haut, taille - nh - haut), (gauche, taille - nl - gauche), (0, 0)),
        mode="reflect",
    )
    return im.astype(np.uint8)


def vers_tenseur(image_carree):
    import torch

    tableau = np.ascontiguousarray(image_carree.transpose(2, 0, 1)).astype(np.float32) / 255.0
    return torch.from_numpy(tableau)[None]


def predire_cnn(modele, image_carree, temperature):
    import torch

    tenseur = vers_tenseur(image_carree)
    with torch.no_grad():
        logits = modele(tenseur).cpu().numpy()[0]
        vecteur = modele.embedding(tenseur).cpu().numpy()[0]
    z = logits / temperature
    z = z - z.max()
    e = np.exp(z)
    probabilites = e / e.sum()
    return logits, vecteur, probabilites


def verdict_hors_domaine(vecteur, probabilites, ood):
    distances = []
    for centre in ood["centroides"]:
        diff = vecteur.astype(np.float64) - centre
        distances.append(float(np.sqrt(max(diff @ ood["precision"] @ diff, 0.0))))
    distance = min(distances)
    confiance = float(probabilites.max())
    return {
        "distance": distance,
        "confiance": confiance,
        "trop_loin": distance > ood["seuil_maha"],
        "pas_sur": confiance < ood["seuil_confiance"],
    }


def carte_chaleur(modele, image_carree, classe, nom_modele):
    """Je montre les endroits de la photo qui ont compté pour la classe choisie."""
    import torch
    import torch.nn.functional as F

    couche = modele.features[-1] if "Transfert" in nom_modele else modele.bloc4
    garde = {}

    def crochet(module, entrees, sortie):
        sortie.retain_grad()
        garde["carte"] = sortie

    manche = couche.register_forward_hook(crochet)
    try:
        modele.zero_grad()
        tenseur = vers_tenseur(image_carree)
        modele(tenseur)[0, classe].backward()
        carte = garde["carte"]
        poids = carte.grad.mean(dim=(2, 3), keepdim=True)
        chaleur = F.relu((poids * carte).sum(dim=1, keepdim=True))
        taille = image_carree.shape[0]
        chaleur = F.interpolate(chaleur, (taille, taille), mode="bilinear", align_corners=False)[0, 0]
        chaleur = chaleur.detach().numpy()
        return (chaleur - chaleur.min()) / (chaleur.max() - chaleur.min() + 1e-8)
    finally:
        manche.remove()


def exemples_cnn():
    """Une photo par classe du test externe, une par classe hors domaine."""
    liste = []
    for classe_en, classe_fr in zip(CLASSES_EN, CLASSES_FR):
        dossier = os.path.join(DOSSIER_CNN, "external-test", classe_en)
        if os.path.isdir(dossier):
            fichiers = sorted(f for f in os.listdir(dossier) if f.lower().endswith(".jpg"))
            if fichiers:
                liste.append((f"Test externe : {classe_fr}", os.path.join(dossier, fichiers[len(fichiers) // 2])))
    dossier_hors = os.path.join(DOSSIER_CNN, "external-test", "hors-domaine")
    if os.path.isdir(dossier_hors):
        for sous_dossier in sorted(os.listdir(dossier_hors)):
            chemin_sous = os.path.join(dossier_hors, sous_dossier)
            if not os.path.isdir(chemin_sous):
                continue
            fichiers = sorted(f for f in os.listdir(chemin_sous) if f.lower().endswith(".jpg"))
            if fichiers:
                nom = NOMS_HORS_DOMAINE.get(sous_dossier, sous_dossier)
                liste.append((f"Hors domaine : {nom}", os.path.join(chemin_sous, fichiers[0])))
    return liste


def afficher_cnn():
    st.markdown("### Quatre paysages vus du ciel")
    st.write(
        "Le modèle reçoit une photo de 64 × 64 prise par Sentinel-2 et doit dire "
        "laquelle des quatre scènes elle montre. Deux réseaux ont été entraînés sur "
        "les mêmes images : un petit CNN construit de zéro et un MobileNetV2 venu "
        "d'ImageNet. Les photos de test externes viennent d'un autre capteur, "
        "UC Merced : c'est là qu'on voit ce qui tient vraiment."
    )

    nom_modele = st.radio(
        "Le modèle à interroger",
        list(MODELES_CNN),
        horizontal=True,
        help="Le transfert learning reprend MobileNetV2 déjà entraîné sur ImageNet. "
             "Le CNN de base est le petit réseau construit de zéro dans le notebook.",
    )
    dossier = dossier_modele_cnn(nom_modele)
    chemin_meta = os.path.join(dossier, "metadata.json")
    chemin_ood = os.path.join(dossier, "ood_params.npz")
    if not (os.path.exists(chemin_meta) and os.path.exists(chemin_ood)):
        st.warning(
            "Je ne trouve pas les fichiers de ce modèle dans "
            f"`{os.path.relpath(dossier, ICI)}`. Il faut lancer le notebook "
            "CNN_EuroSAT_PyTorch.ipynb jusqu'au bout avant de l'interroger."
        )
        return

    meta = charger_metadata_cnn(dossier)
    ood = charger_ood_cnn(chemin_ood)
    temperature = float(meta["calibration"]["temperature"])
    taille = int(meta["taille_entree"])
    nom_module = "modele_cnn_transfert" if "Transfert" in nom_modele else "modele_cnn_base"
    try:
        modele = charger_modele_cnn(dossier, nom_module)
    except Exception as erreur:
        st.error(
            f"Le modèle n'a pas pu se charger ({type(erreur).__name__} : {erreur}). "
            "Vérifiez que `modele_pytorch.py` est bien à côté de `model.safetensors`."
        )
        return

    met = meta["metriques"]
    colonnes = st.columns(4)
    colonnes[0].metric("Validation", f"{met['validation']['accuracy']:.1%}")
    colonnes[1].metric("Test interne", f"{met['test_interne']['accuracy']:.1%}")
    colonnes[2].metric("Test externe", f"{met['test_externe']['accuracy']:.1%}")
    colonnes[3].metric("Température", f"{temperature:.2f}")
    st.caption(
        "La validation a réglé le modèle et les seuils. Le test interne est un morceau "
        "d'EuroSAT mis de côté dès le départ. Le test externe, lui, change de capteur "
        "et d'échelle : c'est le plus dur des trois."
    )

    onglet_prediction, onglet_resultats, onglet_refus = st.tabs(
        ["Une photo à lire", "Les résultats des tests", "Les photos refusées"]
    )

    with onglet_prediction:
        source = st.radio("D'où vient la photo ?", ["La mienne", "Un exemple"], horizontal=True)
        image_pil = None
        if source == "La mienne":
            verse = st.file_uploader("Photo JPG ou PNG", type=["jpg", "jpeg", "png"])
            if verse is not None:
                try:
                    image_pil = Image.open(io.BytesIO(verse.getvalue()))
                    image_pil.load()
                except Exception:
                    st.error("Ce fichier n'est pas une image lisible. Essayez un JPG ou un PNG.")
                    image_pil = None
        else:
            liste_exemples = exemples_cnn()
            if liste_exemples:
                choix = st.selectbox("Exemple", [nom for nom, _ in liste_exemples])
                image_pil = Image.open(dict(liste_exemples)[choix])
            else:
                st.info("Aucun exemple trouvé dans external-test/.")

        if image_pil is not None:
            image_carree = en_carre(image_pil, taille)
            _, vecteur, probabilites = predire_cnn(modele, image_carree, temperature)
            verdict = verdict_hors_domaine(vecteur, probabilites, ood)
            classe_choisie = int(probabilites.argmax())
            refusee = verdict["trop_loin"] or verdict["pas_sur"]

            colonne_gauche, colonne_droite = st.columns(2)
            with colonne_gauche:
                st.image(image_pil, caption="La photo telle que vous l'avez donnée", width=340)
            with colonne_droite:
                st.image(image_carree, caption=f"Recadrée en {taille} × {taille} pour le modèle", width=340)

            if refusee:
                raisons = []
                if verdict["trop_loin"]:
                    raisons.append(
                        f"elle est trop loin des classes connues (distance {verdict['distance']:.1f}, "
                        f"maximum accepté {ood['seuil_maha']:.1f})"
                    )
                if verdict["pas_sur"]:
                    raisons.append(
                        f"le modèle hésite trop (confiance {verdict['confiance']:.2f}, "
                        f"minimum accepté {ood['seuil_confiance']:.2f})"
                    )
                st.warning(
                    "**Je ne donne pas de classe pour cette photo.** "
                    "Elle sort de ce que le modèle a appris : " + " et ".join(raisons) + "."
                )
            else:
                st.success(
                    f"**{CLASSES_FR[classe_choisie]}.** "
                    f"Le modèle est sûr à {probabilites[classe_choisie]:.0%}. "
                    "C'est une probabilité corrigée, pas une certitude."
                )

            st.markdown("**Les quatre classes, de la plus probable à la moins probable :**")
            for indice in np.argsort(-probabilites):
                st.progress(
                    float(probabilites[indice]),
                    text=f"{CLASSES_FR[indice]} : {probabilites[indice]:.1%}",
                )

            colonnes = st.columns(3)
            colonnes[0].metric("Confiance", f"{verdict['confiance']:.2f}",
                               f"minimum {ood['seuil_confiance']:.2f}")
            colonnes[1].metric("Distance aux classes", f"{verdict['distance']:.1f}",
                               f"maximum {ood['seuil_maha']:.1f}")
            colonnes[2].metric("Probabilité la plus haute", f"{probabilites.max():.2f}")

            with st.expander("Le détail du calcul"):
                st.write(f"Température : T = {temperature:.2f}, calculée en validation.")
                st.write(
                    "La distance se mesure dans le vecteur que le réseau calcule à partir "
                    "de la photo, par rapport aux centres des quatre classes. Si un seul "
                    "des deux contrôles échoue, je refuse la photo."
                )

            if st.button("Montrer où le modèle regarde"):
                try:
                    import cv2

                    chaleur = carte_chaleur(modele, image_carree, classe_choisie, nom_modele)
                    coloree = cv2.applyColorMap((chaleur * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1]
                    superpose = np.clip(0.55 * image_carree + 0.45 * coloree, 0, 255).astype(np.uint8)
                    colonne_a, colonne_b = st.columns(2)
                    colonne_a.image(image_carree, caption="Pour le modèle", width=300)
                    colonne_b.image(superpose, caption="Le rouge : les endroits qui ont compté", width=300)
                except Exception as erreur:
                    st.error(f"La carte n'a pas pu se dessiner ({type(erreur).__name__} : {erreur}).")
        else:
            st.info(
                "Déposez une photo, ou prenez un exemple. Si ce n'est pas un paysage vu "
                "du dessus, le modèle a le droit de refuser."
            )

    with onglet_resultats:
        st.markdown(f"**Les trois jeux de test avec {nom_modele}**")
        st.write(
            "La validation a servi à régler le modèle et à choisir les seuils. Le test "
            "interne est un bout d'EuroSAT mis de côté dès le départ. Le test externe "
            "vient d'UC Merced : des photos aériennes américaines, prises par avion, "
            "pas des images Sentinel-2."
        )
        lignes_tableau = []
        for jeu, etiquette in [
            ("validation", "Validation"),
            ("test_interne", "Test interne"),
            ("test_externe", "Test externe (UC Merced)"),
        ]:
            m = met[jeu]
            lignes_tableau.append({
                "jeu": etiquette,
                "exactitude": m["accuracy"],
                "précision": m["precision"],
                "rappel": m["recall"],
                "F1": m["f1"],
                "AUC": m["auc"],
                "ECE": m["ece"],
            })
        st.markdown(tableau_markdown(lignes_tableau))

        st.markdown(
            "**Matrice de confusion du test externe** "
            "(lignes : la vraie classe, colonnes : la classe donnée)"
        )
        matrice = np.array(met["test_externe"]["matrice_confusion"])
        st.markdown(tableau_markdown([
            {"vraie classe": CLASSES_FR[i], **{CLASSES_FR[j]: int(matrice[i, j]) for j in range(4)}}
            for i in range(4)
        ]))

        st.markdown("**Des photos un peu abîmées**")
        st.write(
            "Je reprends des photos de validation et je les modifie : moins de lumière, "
            "du bruit, un coup de flou. Le modèle ne les avait jamais vues comme ça."
        )
        noms_modifs = {
            "propre": "Photo normale",
            "luminosite_basse": "Lumière réduite",
            "luminosite_haute": "Lumière augmentée",
            "contraste_bas": "Contraste réduit",
            "contraste_haut": "Contraste augmenté",
            "bruit": "Bruit ajouté",
            "flou": "Photo floue",
            "gris": "Niveaux de gris",
        }
        corruptions = met.get("robustesse_corruptions_validation", {})
        if corruptions:
            st.markdown(tableau_markdown([{
                "modification": noms_modifs.get(nom, nom),
                "exactitude": valeurs["accuracy"],
                "F1": valeurs["f1"],
                "AUC": valeurs["auc"],
            } for nom, valeurs in corruptions.items()]))

        st.markdown("**Les probabilités sont-elles honnêtes ?**")
        cal = meta["calibration"]
        st.write(
            f"En validation, l'ECE passe de {cal['ece_validation_avant']:.3f} à "
            f"{cal['ece_validation_apres']:.3f} après correction par la température "
            f"(T = {cal['temperature']:.2f}). Sur le test externe : "
            f"{cal['ece_test_externe_brute']:.3f} avant, {cal['ece_test_externe_calibree']:.3f} après. "
            "Plus l'ECE est basse, moins le modèle annonce 90 % quand il a raison 70 % du temps."
        )

        for nom_fichier, titre in [
            ("matrices_confusion.png", "Matrices de confusion des trois jeux"),
            ("gradcam.png", "Où le modèle regarde, sur des photos du test externe"),
        ]:
            chemin_image = os.path.join(dossier, nom_fichier)
            if os.path.exists(chemin_image):
                st.image(chemin_image, caption=titre, width="stretch")

    with onglet_refus:
        st.markdown("**Quand je préfère ne rien dire**")
        st.write(
            f"Deux contrôles gardent la porte. La distance aux quatre classes doit rester "
            f"sous {ood['seuil_maha']:.1f}, et la confiance au-dessus de "
            f"{ood['seuil_confiance']:.2f}. En validation, chaque seuil laisse passer 95 % "
            "des photos. Si un contrôle échoue, pas de classe affichée : mieux vaut un "
            "refus qu'une réponse inventée."
        )
        acceptation = meta.get("ood", {}).get("acceptation", {})
        if acceptation:
            st.markdown(tableau_markdown([{
                "jeu": nom.replace("_", " "),
                "distance acceptée": valeurs["mahalanobis"],
                "confiance acceptée": valeurs["confiance"],
                "les deux acceptés": valeurs["combine"],
            } for nom, valeurs in acceptation.items()]))
            st.write(
                "Sur les photos UC Merced d'autres classes (plages, ports, parkings, "
                f"rivières, pistes), {meta['ood']['taux_rejet_hors_domaine_distance']:.0%} "
                "sont refusées rien qu'avec la distance."
            )

        liste_hors = [(nom, chemin) for nom, chemin in exemples_cnn() if nom.startswith("Hors domaine")]
        if liste_hors and st.button("Passer ces photos au modèle choisi"):
            colonnes = st.columns(len(liste_hors))
            for colonne, (nom, chemin) in zip(colonnes, liste_hors):
                with colonne:
                    image_ex = Image.open(chemin)
                    st.image(image_ex, caption=nom, width="stretch")
                    image_carree = en_carre(image_ex, taille)
                    _, vecteur_ex, _ = predire_cnn(modele, image_carree, temperature)
                    verdict_ex = verdict_hors_domaine(vecteur_ex, np.array([0.25, 0.25, 0.25, 0.25]), ood)
                    st.write(
                        f"Distance : {verdict_ex['distance']:.1f} "
                        f"({'trop loin, refusée' if verdict_ex['trop_loin'] else 'acceptée'})"
                    )

        st.caption(
            "Essayez aussi un portrait, un dessin ou une photo prise au sol : le modèle "
            "doit refuser, ce sont des images qu'il n'a jamais apprises."
        )


# =====================================================================
# Onglet LSTM : Boeing
# =====================================================================
@st.cache_resource(show_spinner="Chargement de l'ensemble LSTM")
def preparer_lstm(chemin_checkpoint):
    import torch

    # Checkpoint produit par ce projet : relecture locale avec weights_only=False.
    checkpoint = torch.load(chemin_checkpoint, map_location="cpu", weights_only=False)
    modeles = []
    for etat in checkpoint["state_dicts"]:
        modele = build_model(len(checkpoint["feature_columns"]), checkpoint["model_config"])
        modele.load_state_dict(etat)
        modele.eval()
        modeles.append(modele)
    return checkpoint, modeles


@st.cache_data(show_spinner="Calcul des indicateurs de Boeing")
def charger_donnees_boeing():
    ba = load_ohlcv_csv(os.path.join(DOSSIER_LSTM, "data", "raw", "BA_daily_yahoo.csv"))
    featured = add_features(ba)
    return ba, featured


def prevoir_avec_checkpoint(checkpoint, modeles, featured):
    scaler_car = RobustScalerNP.from_dict(checkpoint["feature_scaler"])
    scaler_cible = RobustScalerNP.from_dict(checkpoint["target_scaler"])
    lookback = int(checkpoint["model_config"]["lookback"])
    fenetre = last_window(featured, checkpoint["feature_columns"], scaler_car, lookback)
    cumret = ensemble_cumulative_returns(modeles, fenetre, scaler_cible)[0]
    cumret = float(checkpoint["shrinkage_alpha"]) * cumret
    return build_forecast_frame(
        featured.index.max(),
        float(featured["Close"].iloc[-1]),
        cumret,
        residual_quantiles=checkpoint["residual_quantiles"],
        horizon=int(checkpoint["model_config"]["horizon"]),
    )


def lire_csv_ohlcv(fichier):
    """Lit un CSV OHLCV souple : Date, Open, High, Low, Close, Volume, Adj Close."""
    df = pd.read_csv(fichier)
    colonnes = {str(c).strip().lower(): c for c in df.columns}

    def trouver(*noms):
        for nom in noms:
            if nom in colonnes:
                return colonnes[nom]
        return None

    col_date = trouver("date", "datetime", "time", "timestamp")
    col_close = trouver("close", "cloture", "clôture", "adj close")
    if col_date is None or col_close is None:
        raise ValueError("Il faut au moins une colonne Date et une colonne Close.")
    df = df.rename(columns={col_date: "Date", col_close: "Close"})
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).set_index("Date").sort_index()
    for nom, aliases in {
        "Open": ("open", "ouverture"),
        "High": ("high", "plus haut"),
        "Low": ("low", "plus bas"),
        "Volume": ("volume",),
        "Adj Close": ("adj close", "adj_close"),
    }.items():
        col = trouver(*aliases)
        if col is not None and col in df.columns:
            df[nom] = pd.to_numeric(df[col], errors="coerce")
        elif nom in df.columns:
            df[nom] = pd.to_numeric(df[nom], errors="coerce")
        else:
            df[nom] = np.nan
    df["Open"] = df["Open"].fillna(df["Close"])
    df["High"] = df["High"].fillna(df[["Open", "Close"]].max(axis=1))
    df["Low"] = df["Low"].fillna(df[["Open", "Close"]].min(axis=1))
    df["Volume"] = df["Volume"].fillna(0)
    df["Adj Close"] = df["Adj Close"].fillna(df["Close"])
    df = df[["Open", "High", "Low", "Close", "Adj Close", "Volume"]]
    return clean_ohlcv(df)


def controler_domaine_lstm(df, featured, vol_reference):
    """Les raisons de refuser un historique qui ne ressemble pas à Boeing."""
    soucis = []
    if len(df) < 120:
        soucis.append(
            f"il faut au moins 120 séances (60 de chauffe pour les indicateurs, "
            f"60 pour la fenêtre du modèle) ; ce fichier en contient {len(df)}"
        )
    if featured is None or len(featured) < 60:
        soucis.append("après calcul des indicateurs, il reste moins de 60 séances exploitables")
        return soucis
    if not np.isfinite(featured[FEATURE_COLUMNS].to_numpy(dtype=float)).all():
        soucis.append("certaines valeurs sont infinies ou manquantes")
    if (featured["Close"] <= 0).any():
        soucis.append("certains cours sont nuls ou négatifs")
    variation = featured["Close"].pct_change().abs().max()
    if variation > 0.5:
        soucis.append(
            f"une séance bouge de {variation:.0%} : ce n'est pas un cours de Boeing plausible, "
            "ou le fichier mélange plusieurs actifs"
        )
    vol = float(featured["vol20"].iloc[-20:].median())
    ratio = vol / max(vol_reference, EPS)
    if ratio > 4 or ratio < 0.25:
        soucis.append(
            f"la volatilité récente ({vol:.4f}) est {ratio:.1f} fois celle de Boeing "
            f"({vol_reference:.4f}) : le modèle n'a pas appris ce régime"
        )
    return soucis


def figure_prevision_lstm(ba, prevision):
    fig, ax = plt.subplots(figsize=(11, 4.2))
    recent = ba["Close"].iloc[-80:]
    ax.plot(recent.index, recent.values, lw=1.4, color="#1f4e79", label="Clôtures connues")
    dates_prev = pd.to_datetime(prevision["date_prevue"])
    ax.plot(dates_prev, prevision["prix_prevu_usd"], marker="o", ms=3.5, lw=1.6,
            color="#c0392b", label="Prévision centrale")
    ax.fill_between(dates_prev, prevision["borne_basse_80pct_usd"], prevision["borne_haute_80pct_usd"],
                    color="#c0392b", alpha=0.18, label="Intervalle empirique à 80 %")
    ax.axvline(recent.index[-1], color="grey", ls="--", lw=1)
    ax.set_ylabel("USD")
    ax.set_title("Boeing, 80 dernières clôtures et 20 séances prévues")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def figure_historique_predictions(historique):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [2, 1]})
    dates = pd.to_datetime(historique["date_origine"])
    ax1.plot(dates, historique["prix_reel_j20_usd"], lw=1.4, color="#1f4e79", label="Prix réel à j+20")
    ax1.plot(dates, historique["prix_prevu_j20_usd"], lw=1.2, color="#c0392b", alpha=0.85,
             label="Prix prévu à j+20")
    ax1.set_title("Prévision à 20 séances contre cours réel, bloc de test")
    ax1.set_ylabel("USD")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.25)

    ax2.scatter(historique["prix_reel_j20_usd"], historique["prix_prevu_j20_usd"], s=10,
                color="#1f4e79", alpha=0.6)
    bornes = [
        min(historique["prix_reel_j20_usd"].min(), historique["prix_prevu_j20_usd"].min()),
        max(historique["prix_reel_j20_usd"].max(), historique["prix_prevu_j20_usd"].max()),
    ]
    ax2.plot(bornes, bornes, ls="--", color="#c0392b", lw=1, label="Prévision parfaite")
    ax2.set_xlabel("Réel à j+20 (USD)")
    ax2.set_ylabel("Prévu à j+20 (USD)")
    ax2.set_title("Chaque point est une origine")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def afficher_lstm():
    st.markdown("### Le cours de Boeing, lu par un LSTM")
    st.write(
        "À chaque clôture, le modèle regarde les 60 séances qui précèdent et rend les "
        "20 rendements cumulés qui suivent. Le prix se reconstruit ensuite par "
        "exponentiation. Trois graines forment l'ensemble, et un facteur de shrinkage "
        "rapproche la prévision du baseline plat quand la validation le demande."
    )

    chemin_prod = os.path.join(MODELES_LSTM, "ba_lstm_20d_production.pt")
    chemin_cand = os.path.join(MODELES_LSTM, "ba_lstm_20d_candidate.pt")
    if not os.path.exists(chemin_prod):
        st.warning(
            "Le checkpoint de production n'est pas encore là. Lancez le notebook "
            "`notebooks/01_LSTM_Boeing_prediction_20_jours.ipynb` jusqu'à la section 9."
        )
        return

    checkpoint, modeles = preparer_lstm(chemin_prod)
    ba, featured = charger_donnees_boeing()
    prevision = prevoir_avec_checkpoint(checkpoint, modeles, featured)
    prevision["date_prevue"] = pd.to_datetime(prevision["date_prevue"]).dt.date

    vol_reference = float(featured["vol20"].median())
    dernier_close = float(ba["Close"].iloc[-1])
    derniere_date = ba.index.max().date()
    colonnes = st.columns(5)
    colonnes[0].metric("Dernière clôture", f"{dernier_close:.2f} USD", str(derniere_date))
    colonnes[1].metric("Prévision à j+20", f"{prevision['prix_prevu_usd'].iloc[-1]:.2f} USD")
    colonnes[2].metric("Variation à j+20",
                       f"{(prevision['prix_prevu_usd'].iloc[-1] / dernier_close - 1) * 100:+.1f} %")
    colonnes[3].metric("Shrinkage", f"{checkpoint['shrinkage_alpha']:.2f}")
    colonnes[4].metric("Fenêtre", f"{checkpoint['model_config']['lookback']} × "
                                 f"{checkpoint['model_config']['input_features']} variables")
    if str(derniere_date) != checkpoint.get("forecast_origin_date"):
        st.caption(
            f"Le checkpoint a été écrit après la séance du "
            f"{checkpoint.get('forecast_origin_date')} ; le fichier de cours va jusqu'au "
            f"{derniere_date}. Les indicateurs sont recalculés sur la donnée la plus récente, "
            "les poids restent ceux du checkpoint."
        )

    onglets = st.tabs([
        "La prévision", "L'historique vérifié", "Les métriques",
        "Les analyses", "Le modèle", "La sauvegarde",
    ])

    # ----------------------------------------------------------- prévision
    with onglets[0]:
        st.markdown("**Les 20 prochaines séances**")
        st.write(
            "Les dates sont des jours ouvrés hors fériés fédéraux américains. Le calendrier "
            "exact du NYSE peut différer d'une séance. L'intervalle à 80 % vient des erreurs "
            "passées du modèle, pas d'une loi supposée."
        )
        lignes = []
        for _, ligne in prevision.iterrows():
            lignes.append({
                "séance": str(ligne["date_prevue"]),
                "horizon": int(ligne["horizon_jours"]),
                "prix central": round(float(ligne["prix_prevu_usd"]), 2),
                "borne basse 80 %": round(float(ligne["borne_basse_80pct_usd"]), 2),
                "borne haute 80 %": round(float(ligne["borne_haute_80pct_usd"]), 2),
            })
        st.markdown(tableau_markdown(lignes))
        figure_matplotlib(figure_prevision_lstm(ba, prevision))

        st.markdown("**Un historique que je n'ai pas appris**")
        st.write(
            "Le modèle ne travaille que sur des séries qui ressemblent à Boeing. Un fichier "
            "trop court, avec des trous, des cours nuls ou une volatilité quatre fois plus "
            "forte est refusé : mieux vaut aucune prévision qu'une trajectoire inventée."
        )
        fichier = st.file_uploader("Un CSV OHLCV à tester (Date, Open, High, Low, Close, Volume)",
                                   type=["csv"])
        if fichier is not None:
            try:
                df_autre = lire_csv_ohlcv(fichier)
                featured_autre = add_features(df_autre)
                soucis = controler_domaine_lstm(df_autre, featured_autre, vol_reference)
                if soucis:
                    st.warning(
                        "**Je ne prévois pas sur ce fichier.** " + " ; ".join(soucis) + "."
                    )
                else:
                    prevision_autre = prevoir_avec_checkpoint(checkpoint, modeles, featured_autre)
                    st.success(
                        f"Historique accepté : {len(df_autre)} séances, du "
                        f"{df_autre.index.min().date()} au {df_autre.index.max().date()}. "
                        f"Prévision à j+20 : {prevision_autre['prix_prevu_usd'].iloc[-1]:.2f} USD."
                    )
                    st.markdown(tableau_markdown([
                        {
                            "séance": str(pd.Timestamp(ligne["date_prevue"]).date()),
                            "horizon": int(ligne["horizon_jours"]),
                            "prix central": round(float(ligne["prix_prevu_usd"]), 2),
                            "borne basse 80 %": round(float(ligne["borne_basse_80pct_usd"]), 2),
                            "borne haute 80 %": round(float(ligne["borne_haute_80pct_usd"]), 2),
                        }
                        for _, ligne in prevision_autre.iterrows()
                    ]))
            except Exception as erreur:
                st.error(f"Je n'ai pas pu lire ce fichier ({type(erreur).__name__} : {erreur}).")

    # ----------------------------------------------------------- historique vérifié
    with onglets[1]:
        st.markdown("**Les prévisions déjà faites, remises en face des cours réels**")
        st.write(
            "Le modèle candidat a été entraîné jusqu'en 2023, arrêté sur la validation, "
            "puis lu une seule fois sur les séances 2024-2026. Chaque point ci-dessous est "
            "une prévision faite à une date où la suite n'était pas encore connue. Les "
            "cours réels viennent de l'historique Yahoo Finance du projet."
        )
        chemin_resume = os.path.join(SORTIES_LSTM, "verification", "verification_summary.json")
        chemin_hist = os.path.join(SORTIES_LSTM, "verification", "historique_predictions_test.csv")
        if not (os.path.exists(chemin_resume) and os.path.exists(chemin_hist)):
            st.info(
                "Le contrôle n'a pas encore été écrit. Lancez "
                "`python scripts/verify_predictions.py` depuis le dossier LSTM."
            )
        else:
            with open(chemin_resume, encoding="utf-8") as f:
                resume = json.load(f)
            source = resume.get("source_yahoo", {})
            predictions = resume.get("predictions_candidat", {})
            if source.get("extrait_disponible"):
                if source.get("conforme"):
                    st.success(
                        f"Le fichier du projet colle à Yahoo Finance : écart maximum de "
                        f"{source['ecart_max_usd']:.4f} USD sur les {source['dates_communes']} "
                        f"dernières séances communes. Dernière clôture : "
                        f"{source['derniere_cloture_yahoo']:.2f} USD le "
                        f"{source['derniere_date_fichier']}."
                    )
                else:
                    st.warning(
                        f"Écart maximum de {source.get('ecart_max_usd', float('nan')):.4f} USD "
                        "entre le fichier du projet et l'extrait Yahoo récent."
                    )
            if predictions.get("checkpoint_disponible"):
                m = predictions["metriques"]
                colonnes = st.columns(5)
                colonnes[0].metric("RMSE moyen", f"{m['rmse_usd']:.2f} USD")
                colonnes[1].metric("MAE moyen", f"{m['mae_usd']:.2f} USD")
                colonnes[2].metric("MAPE", f"{m['mape_pct']:.2f} %")
                colonnes[3].metric("Gain face au plat", f"{m['gain_rmse_vs_naif_pct']:+.2f} %")
                colonnes[4].metric("Sens de variation", f"{m['direction_accuracy_pct']:.1f} %")
                st.write(
                    f"Le bloc de test compte {predictions['origines_test']} origines, du "
                    f"{predictions['premiere_origine']} au {predictions['derniere_origine']}. "
                    f"La couverture de l'intervalle à 80 % est de "
                    f"{predictions['couverture_intervalle_80_moyenne']:.1%} en moyenne, et de "
                    f"{predictions['couverture_intervalle_80_j20']:.1%} à j+20. "
                    "Un intervalle qui couvre trop est trop large ; un intervalle qui couvre "
                    "trop peu est malhonnête."
                )
                historique = pd.read_csv(chemin_hist)
                figure_matplotlib(figure_historique_predictions(historique))
                with st.expander("Le détail, origine par origine"):
                    st.markdown(tableau_markdown([
                        {
                            "origine": ligne["date_origine"],
                            "clôture": ligne["cloture_origine_usd"],
                            "prévu j+20": ligne["prix_prevu_j20_usd"],
                            "réel j+20": ligne["prix_reel_j20_usd"],
                            "erreur": ligne["erreur_j20_usd"],
                            "dans l'intervalle": "oui" if ligne["dans_intervalle_80_j20"] else "non",
                        }
                        for _, ligne in historique.tail(30).iterrows()
                    ]))
            else:
                st.info("Le checkpoint candidat n'est pas encore sauvegardé.")

    # ----------------------------------------------------------- métriques
    with onglets[2]:
        st.markdown("**Ce que valent les chiffres, et contre quoi**")
        if os.path.exists(chemin_cand):
            checkpoint_cand, _ = preparer_lstm(chemin_cand)
            met = checkpoint_cand.get("candidate_test_metrics", {})
            if met:
                colonnes = st.columns(4)
                colonnes[0].metric("RMSE test", f"{met.get('rmse_usd', float('nan')):.2f} USD")
                colonnes[1].metric("Gain vs baseline plat", f"{met.get('gain_rmse_vs_naif_pct', float('nan')):+.2f} %")
                colonnes[2].metric("Gain à j+20", f"{met.get('gain_jour20_pct', float('nan')):+.2f} %")
                colonnes[3].metric("Sens", f"{met.get('direction_accuracy_pct', float('nan')):.1f} %")
            st.caption(
                "Les métriques décrivent le protocole candidat, pas les poids de production "
                "réentraînés sur toute la période. Les confondre serait la faute classique."
            )

        chemin_metriques = os.path.join(SORTIES_LSTM, "candidate_metrics_by_horizon.csv")
        if os.path.exists(chemin_metriques):
            table = pd.read_csv(chemin_metriques)
            test = table[(table["bloc"] == "test") & (table["modele"] == "ensemble_retreci")]
            if len(test):
                st.markdown("**Horizon par horizon, sur le test**")
                st.markdown(tableau_markdown([
                    {
                        "horizon": int(ligne["horizon_jours"]),
                        "RMSE LSTM": round(float(ligne["rmse_usd"]), 2),
                        "RMSE baseline plat": round(float(ligne["rmse_naif_usd"]), 2),
                        "gain": round(float(ligne["gain_rmse_vs_naif_pct"]), 1),
                        "sens %": round(float(ligne["direction_accuracy_pct"]), 1),
                    }
                    for _, ligne in test.iterrows()
                ]))

        chemin_lookback = os.path.join(SORTIES_LSTM, "lookback_comparison.csv")
        if os.path.exists(chemin_lookback):
            st.markdown("**Le choix de la fenêtre, décidé sur la validation**")
            lookback = pd.read_csv(chemin_lookback)
            st.markdown(tableau_markdown([
                {
                    "fenêtre": int(ligne["fenetre_seances"]),
                    "RMSE validation": round(float(ligne["rmse_validation_usd"]), 2),
                    "gain validation": round(float(ligne["gain_vs_naif_validation_pct"]), 2),
                    "RMSE test": round(float(ligne["rmse_test_usd"]), 2),
                    "gain test": round(float(ligne["gain_vs_naif_test_pct"]), 2),
                }
                for _, ligne in lookback.iterrows()
            ]))
            st.caption(
                "La fenêtre de 60 séances est retenue sur la validation. Le classement du "
                "test n'a pas servi à la choisir ; s'il avait été meilleur avec 30, cela "
                "n'aurait pas été une raison de changer après coup."
            )

        for nom, titre in [
            ("09_courbes_entrainement.png", "Les courbes d'entraînement de l'ensemble candidat"),
            ("10_rmse_par_horizon.png", "Le RMSE du LSTM et celui du baseline plat, horizon par horizon"),
            ("11_origines_test.png", "Trois origines du test : la trajectoire prévue et la trajectoire réelle"),
            ("12_residus_test.png", "Les résidus du test, à j+20 et par horizon"),
        ]:
            chemin = os.path.join(SORTIES_LSTM, "figures", nom)
            if os.path.exists(chemin):
                st.image(chemin, caption=titre, width="stretch")

    # ----------------------------------------------------------- analyses
    with onglets[3]:
        st.markdown("**Les analyses qui ont précédé le modèle**")
        st.write(
            "Rien de tout cela n'entre dans le réseau : ce sont les contrôles qui ont "
            "décidé du prétraitement. Prix et volume, rendements et volatilité, saisonnalité "
            "annuelle, mémoire de la volatilité, corrélation avec le S&P 500, corrélation "
            "entre variables, et découpage temporel."
        )
        analyses = [
            ("01_prix_volume_evenements.png", "Boeing depuis 2010 : cours, volume et quatre chocs marquants."),
            ("02_rendements_volatilite.png", "Les rendements journaliers et la volatilité qui les accompagne."),
            ("03_rendements_annuels.png", "Le rendement de chaque année civile, en une barre par année."),
            ("04_acf_rendements_carres.png", "L'autocorrélation des rendements et de leurs carrés : la volatilité se souvient, le rendement beaucoup moins."),
            ("05_correlation_spy.png", "Boeing et le S&P 500 : corrélation globale, récente, et glissante sur 60 séances."),
            ("06_correlation_variables.png", "Les 13 variables d'entrée, corrélées entre elles."),
            ("07_decoupage_temporel.png", "Le découpage chronologique : entraînement, validation, test, avec la purge de 20 séances."),
        ]
        for nom, legende in analyses:
            chemin = os.path.join(SORTIES_LSTM, "figures", nom)
            if os.path.exists(chemin):
                st.image(chemin, caption=legende, width="stretch")

        st.markdown("**Ce que les tests ont dit**")
        st.write(
            "Le prix n'est pas stationnaire, les rendements le sont à peu près, leurs queues "
            "sont épaisses et la volatilité arrive en grappes. D'où des variables causales "
            "en rendements, une normalisation robuste (médiane et écart interquartile), une "
            "perte de Huber, et aucune séance supprimée, pas même mars 2020."
        )

    # ----------------------------------------------------------- modèle
    with onglets[4]:
        st.markdown("**Comment le réseau est construit**")
        st.write(
            "Entrée : 60 séances × 13 variables. LSTM de 32 unités, dropout de 0,35, LSTM "
            "de 16 unités. Un pooling par attention apprend un poids par séance au lieu de "
            "tout faire reposer sur la dernière. Tête dense de 32 unités avec ReLU, dropout, "
            "puis une sortie linéaire de 20 rendements cumulés. La prédiction est directe : "
            "pas de récursion où la séance inventée deviendrait l'entrée de la suivante."
        )
        nb_parametres = sum(int(p.numel()) for modele in modeles for p in modele.parameters())
        st.write(f"L'ensemble de production compte {len(modeles)} modèles, soit "
                 f"{nb_parametres:,} paramètres en tout.")

        chemin_archi = os.path.join(SORTIES_LSTM, "figures", "08_architecture_lstm.png")
        if os.path.exists(chemin_archi):
            st.image(chemin_archi, caption="Le schéma de l'architecture retenue", width="stretch")

        st.markdown("**Où l'attention regarde dans la dernière fenêtre**")
        chemin_attention = os.path.join(SORTIES_LSTM, "figures", "14_attention_derniere_fenetre.png")
        if os.path.exists(chemin_attention):
            st.image(chemin_attention, caption="Les poids d'attention de la graine 42 sur les 60 dernières séances", width="stretch")
        st.caption(
            "Un poids élevé veut dire que la sortie LSTM de cette séance pèse davantage dans "
            "la moyenne finale. Ce n'est ni une preuve causale ni une explication : deux "
            "séances corrélées peuvent se partager le poids."
        )

        st.markdown("**L'importance par permutation**")
        chemin_importance = os.path.join(SORTIES_LSTM, "figures", "15_importance_permutation.png")
        if os.path.exists(chemin_importance):
            st.image(chemin_importance, caption="La hausse du RMSE quand une variable est brouillée", width="stretch")
        st.caption(
            "Une variable dont le brouillage dégrade beaucoup la prévision portait de "
            "l'information pour ce modèle précis, sur cette période précise. Comme ret5, "
            "ret20 et les distances aux moyennes mobiles se recouvrent, l'importance est "
            "partagée entre voisines : ce n'est pas un classement des causes économiques."
        )

    # ----------------------------------------------------------- sauvegarde
    with onglets[5]:
        st.markdown("**Ce qui est écrit sur le disque, et comment le relire**")
        st.write(
            "Le LSTM est sauvegardé en PyTorch, en deux checkpoints : le candidat, dont les "
            "métriques de test sont sans ambiguïté, et la production, réentraînée sur toute "
            "la fenêtre avec une validation interne. Les deux approches du CNN, elles, sont "
            "sauvegardées en safetensors avec leur définition `modele_pytorch.py` : c'est le "
            "format recommandé côté PyTorch, sans pickle."
        )
        chemin_metadata = os.path.join(MODELES_LSTM, "model_metadata.json")
        if os.path.exists(chemin_metadata):
            with open(chemin_metadata, encoding="utf-8") as f:
                metadata = json.load(f)
            st.markdown(tableau_markdown([
                {
                    "fichier": cle,
                    "chemin": valeur["path"],
                    "octets": valeur["bytes"],
                    "sha256": valeur["sha256"][:16],
                }
                for cle, valeur in metadata.get("files", {}).items()
            ]))
            st.caption(
                f"Écrit le {metadata.get('created_at_utc', '')[:10]}. Le hash permet de "
                "détecter un checkpoint corrompu ou remplacé."
            )

        st.markdown("**Le contenu des checkpoints**")
        st.markdown(tableau_markdown([
            {"élément": "modèles de l'ensemble", "valeur": f"{len(checkpoint['state_dicts'])} state_dicts"},
            {"élément": "architecture", "valeur": str(checkpoint["model_config"])},
            {"élément": "variables d'entrée", "valeur": f"{len(checkpoint['feature_columns'])}"},
            {"élément": "scaler des variables", "valeur": "médiane et écart interquartile"},
            {"élément": "scaler de la cible", "valeur": "médiane et écart interquartile, borne 20"},
            {"élément": "shrinkage", "valeur": f"{checkpoint['shrinkage_alpha']:.2f}"},
            {"élément": "fenêtre d'apprentissage", "valeur": " au ".join(checkpoint["training_window"])},
            {"élément": "origine de la prévision", "valeur": checkpoint["forecast_origin_date"]},
            {"élément": "version de PyTorch", "valeur": checkpoint.get("torch_version", "")},
        ]))
        st.caption(
            "Le rechargement est testé dans le notebook : reconstruire l'ensemble depuis le "
            "seul fichier doit redonner la même prévision à 1e-5 près."
        )


# =====================================================================
# Page
# =====================================================================
def afficher_page():
    st.markdown(
        """
        <style>
        .bloc-titre {
            position: relative;
            overflow: hidden;
            background:
                radial-gradient(circle at 92% 8%, rgba(244, 201, 93, 0.20), transparent 40%),
                radial-gradient(circle at 4% 110%, rgba(65, 179, 148, 0.28), transparent 52%),
                linear-gradient(118deg, #081b2a 0%, #103647 58%, #155c4b 115%);
            color: #ffffff;
            padding: 34px 38px 30px 38px;
            border-radius: 22px;
            margin-bottom: 20px;
            border: 1px solid rgba(255, 255, 255, 0.08);
            box-shadow: 0 16px 40px rgba(8, 27, 42, 0.28);
        }
        .bloc-titre::after {
            content: "";
            position: absolute;
            right: -80px;
            bottom: -120px;
            width: 300px;
            height: 300px;
            border-radius: 50%;
            border: 1px solid rgba(255, 255, 255, 0.14);
            box-shadow: 0 0 0 34px rgba(255, 255, 255, 0.035),
                        0 0 0 70px rgba(255, 255, 255, 0.022);
            pointer-events: none;
        }
        .bloc-titre .sur-titre {
            display: inline-block;
            margin-bottom: 14px;
            padding: 4px 11px;
            border: 1px solid rgba(255, 255, 255, 0.22);
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.05);
            font-size: 0.72rem;
            letter-spacing: 0.16em;
            text-transform: uppercase;
            color: #a9dccb;
        }
        .bloc-titre h1 {
            margin: 0 0 12px 0;
            max-width: 820px;
            font-size: 2.15rem;
            line-height: 1.18;
            font-weight: 700;
            letter-spacing: -0.015em;
            color: #ffffff;
        }
        .bloc-titre p {
            margin: 0 0 6px 0;
            max-width: 950px;
            font-size: 1.02rem;
            line-height: 1.55;
            color: #eaf2f4;
        }
        .bloc-titre .petit {
            margin-top: 10px;
            font-size: 0.9rem;
            color: #c8dde0;
        }
        .bloc-titre .accent {
            color: #f4c95d;
            font-weight: 600;
        }
        .bloc-titre .etiquettes {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            margin-top: 16px;
        }
        .bloc-titre .etiquette {
            padding: 4px 10px;
            border: 1px solid rgba(255, 255, 255, 0.16);
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.09);
            font-size: 0.78rem;
            color: #e7f3ef;
        }
        @media (max-width: 640px) {
            .bloc-titre { padding: 24px 20px; }
            .bloc-titre h1 { font-size: 1.55rem; }
        }
        div[data-testid="stTabs"] > div:first-child button {
            font-size: 0.95rem;
        }
        </style>
        <div class="bloc-titre">
            <span class="sur-titre">Apprentissage profond</span>
            <h1>Lire un paysage, lire un cours de Bourse</h1>
            <p>Le <span class="accent">CNN</span> reconnaît quatre paysages sur les photos
            satellite d'EuroSAT. Le <span class="accent">LSTM</span> lit soixante séances de
            Boeing et dessine les vingt suivantes. Chacun garde ses réglages, ses chiffres et
            sa manière de refuser ce qu'il ne connaît pas.</p>
            <p class="petit">Passez d'un onglet à l'autre. Tout ce qui s'affiche vient des
            modèles sauvegardés dans le projet. Aucun exemple n'est inventé.</p>
            <div class="etiquettes">
                <span class="etiquette">CNN EuroSAT</span>
                <span class="etiquette">LSTM Boeing</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    onglet_cnn, onglet_lstm = st.tabs([
        "CNN EuroSAT (paysages satellite)",
        "LSTM Boeing (cours de Bourse)",
    ])
    with onglet_cnn:
        afficher_cnn()
    with onglet_lstm:
        afficher_lstm()


if __name__ == "__main__":
    afficher_page()
