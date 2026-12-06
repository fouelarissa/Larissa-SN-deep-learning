# -*- coding: utf-8 -*-
"""Quatre paysages vus par satellite, avec deux modèles PyTorch au choix.

On choisit le modèle dans la barre latérale :
  - Transfert learning : MobileNetV2 déjà entraîné, affinée sur mes photos ;
  - CNN de base : le petit réseau que j'ai construit de zéro.

Chaque modèle vit dans son dossier sous outputs/, avec sa définition
(modele_pytorch.py) et ses poids (model.safetensors). Je charge les deux
avec le même code, comme ça pas de surprise d'un modèle à l'autre.

Lancement :
    streamlit run app_streamlit.py
"""
import importlib.util
import io
import json
import os

import numpy as np
import streamlit as st
from PIL import Image

ICI = os.path.dirname(os.path.abspath(__file__))
SORTIES = os.path.join(ICI, "outputs")
EPS = 1e-6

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

MODELES = {
    "Transfert learning (MobileNetV2)": "transfert_pytorch",
    "CNN de base": "baseline_pytorch",
}


# ------------------------------------------------------------------ fichiers des modèles
def dossier_modele(nom_visible):
    return os.path.join(SORTIES, MODELES[nom_visible])


@st.cache_resource(show_spinner="Chargement du modèle")
def charger_modele(dossier, nom_module):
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


@st.cache_resource(show_spinner="Chargement des seuils")
def charger_ood(chemin_npz):
    z = np.load(chemin_npz)
    return {
        "centroides": z["centroides"].astype(np.float64),
        "precision": z["precision"].astype(np.float64),
        "seuil_maha": float(z["seuil_distance_mahalanobis"]),
        "seuil_confiance": float(z["seuil_confiance"]),
    }


def charger_metadata(dossier):
    with open(os.path.join(dossier, "metadata.json"), encoding="utf-8") as f:
        return json.load(f)


# ------------------------------------------------------------------ préparation de la photo
def en_carre(image_pil, taille):
    """Je mets la photo au carré sans l'étirer : les bords sont complétés par symétrie."""
    im = np.asarray(image_pil.convert("RGB"))
    hauteur, largeur = im.shape[:2]
    echelle = min(taille / largeur, taille / hauteur)
    nl, nh = max(1, round(largeur * echelle)), max(1, round(hauteur * echelle))
    image = Image.fromarray(im).resize((nl, nh), getattr(Image, "Resampling", Image).BILINEAR)
    im = np.asarray(image)
    haut, gauche = (taille - nh) // 2, (taille - nl) // 2
    im = np.pad(
        im,
        ((haut, taille - nh - haut), (gauche, taille - nl - gauche), (0, 0)),
        mode="reflect",
    )
    return im.astype(np.uint8)


def tableau_markdown(lignes):
    """Un petit tableau en texte, sans dépendance à pyarrow."""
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


def vers_tenseur(image_carree):
    import torch

    tableau = np.ascontiguousarray(image_carree.transpose(2, 0, 1)).astype(np.float32) / 255.0
    return torch.from_numpy(tableau)[None]


# ------------------------------------------------------------------ modèle
def predire(modele, image_carree, temperature):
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

    if "Transfert" in nom_modele:
        couche = modele.features[-1]
    else:
        couche = modele.bloc4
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


def exemples():
    """Les photos fournies : une par classe du test externe, une par classe hors domaine."""
    liste = []
    for classe_en, classe_fr in zip(CLASSES_EN, CLASSES_FR):
        dossier = os.path.join(ICI, "external-test", classe_en)
        if os.path.isdir(dossier):
            fichiers = sorted(f for f in os.listdir(dossier) if f.lower().endswith(".jpg"))
            if fichiers:
                liste.append((f"Test externe : {classe_fr}", os.path.join(dossier, fichiers[len(fichiers) // 2])))
    dossier_hors = os.path.join(ICI, "external-test", "hors-domaine")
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


# ------------------------------------------------------------------ page
def afficher_page():
    st.markdown(
        """
        <style>
        .entete {
            background: linear-gradient(120deg, #17452f 0%, #2e7d5b 60%, #7fb069 130%);
            color: #ffffff;
            padding: 26px 30px;
            border-radius: 16px;
            margin-bottom: 18px;
            box-shadow: 0 8px 22px rgba(23, 69, 47, 0.28);
        }
        .entete h1 {
            margin: 0 0 8px 0;
            font-size: 1.8rem;
            font-weight: 700;
            color: #ffffff;
        }
        .entete p {
            margin: 0;
            font-size: 1.02rem;
            line-height: 1.5;
            color: #eef6ee;
        }
        .entete .petit {
            margin-top: 10px;
            font-size: 0.92rem;
            color: #d9ecd9;
        }
        </style>
        <div class="entete">
            <h1>Reconnaître quatre paysages vus du ciel</h1>
            <p>Cultures annuelles, forêt, végétation herbacée, autoroute.
            Déposez une photo : je vous dis laquelle des quatre c'est.
            Si la photo ne ressemble à rien de ce que je connais, je préfère le dire.</p>
            <p class="petit">Photos Sentinel-2 de 64 x 64, comme celles de mon entraînement. Essayez aussi autre chose.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    nom_modele = st.sidebar.radio(
        "Modèle à utiliser",
        list(MODELES),
        help="Le transfert learning reprend MobileNetV2 déjà entraîné. "
             "Le CNN de base est le petit réseau construit de zéro dans le notebook.",
    )
    dossier = dossier_modele(nom_modele)
    chemin_meta = os.path.join(dossier, "metadata.json")
    chemin_ood = os.path.join(dossier, "ood_params.npz")
    if not (os.path.exists(chemin_meta) and os.path.exists(chemin_ood)):
        st.error(
            "Je ne trouve pas les fichiers de ce modèle. "
            "Il faut d'abord lancer le notebook CNN_EuroSAT_PyTorch.ipynb jusqu'au bout."
        )
        st.stop()

    meta = charger_metadata(dossier)
    ood = charger_ood(chemin_ood)
    temperature = float(meta["calibration"]["temperature"])
    taille = int(meta["taille_entree"])
    nom_module = "modele_transfert" if "Transfert" in nom_modele else "modele_base"
    modele = charger_modele(dossier, nom_module)

    with st.sidebar:
        st.subheader("Ce modèle, en chiffres")
        met = meta["metriques"]
        st.write(f"**Validation** : {met['validation']['accuracy']:.3f} d'exactitude")
        st.write(f"**Test interne** : {met['test_interne']['accuracy']:.3f}")
        st.write(f"**Test externe** : {met['test_externe']['accuracy']:.3f} "
                 f"(autre jeu de photos, autre capteur)")
        st.write(f"Température pour les probabilités : **{temperature:.2f}**")
        st.write(f"Distance maximum acceptée : **{ood['seuil_maha']:.1f}**")
        st.write(f"Confiance minimum : **{ood['seuil_confiance']:.2f}**")
        st.caption(
            "Les deux seuils viennent de la validation. "
            "Le test externe n'a servi à rien d'autre qu'à mesurer."
        )

    onglet_prediction, onglet_resultats, onglet_refus = st.tabs(
        ["Prédiction", "Résultats des tests", "Photos refusées"]
    )

    # -------------------------------------------------------------- prédiction
    with onglet_prediction:
        st.subheader("Une photo à regarder de près")
        source = st.radio("D'où vient la photo ?", ["La mienne", "Un exemple"], horizontal=True)
        image_pil = None
        if source == "La mienne":
            verse = st.file_uploader("Photo JPG ou PNG", type=["jpg", "jpeg", "png"])
            if verse is not None:
                image_pil = Image.open(io.BytesIO(verse.getvalue()))
        else:
            liste_exemples = exemples()
            if liste_exemples:
                choix = st.selectbox("Exemple", [nom for nom, _ in liste_exemples])
                image_pil = Image.open(dict(liste_exemples)[choix])
            else:
                st.info("Aucun exemple trouvé dans external-test/.")

        if image_pil is not None:
            image_carree = en_carre(image_pil, taille)
            _, vecteur, probabilites = predire(modele, image_carree, temperature)
            verdict = verdict_hors_domaine(vecteur, probabilites, ood)
            classe_chosie = int(probabilites.argmax())
            refusee = verdict["trop_loin"] or verdict["pas_sur"]

            colonne_gauche, colonne_droite = st.columns(2)
            with colonne_gauche:
                st.image(image_pil, caption="La photo telle que vous l'avez donnée", width=340)
            with colonne_droite:
                st.image(image_carree, caption=f"Recadrée en {taille} x {taille} pour le modèle", width=340)

            if refusee:
                raisons = []
                if verdict["trop_loin"]:
                    raisons.append(
                        f"elle est trop loin (distance {verdict['distance']:.1f}, "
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
                    f"**{CLASSES_FR[classe_chosie]}.** "
                    f"Le modèle est sûr à {probabilites[classe_chosie]:.0%}. "
                    "C'est une probabilité corrigée, pas une certitude."
                )

            st.markdown("**Les quatre classes :**")
            for indice in np.argsort(-probabilites):
                st.progress(
                    float(probabilites[indice]),
                    text=f"{CLASSES_FR[indice]} : {probabilites[indice]:.1%}",
                )

            colonnes = st.columns(3)
            colonnes[0].metric("Confiance", f"{verdict['confiance']:.2f}",
                               f"minimum {ood['seuil_confiance']:.2f}")
            colonnes[1].metric("Distance aux classes connues", f"{verdict['distance']:.1f}",
                               f"maximum {ood['seuil_maha']:.1f}")
            colonnes[2].metric("Probabilité la plus haute", f"{probabilites.max():.2f}")

            with st.expander("Le détail, si ça vous intéresse"):
                st.write(f"Température : T = {temperature:.2f}, calculée en validation.")
                st.write("La distance se mesure dans les vecteurs que le modèle calcule "
                         "à partir de la photo, par rapport aux centres des quatre classes. "
                         "Si un seul des deux contrôles échoue, je refuse la photo.")

            if st.button("Montrer où le modèle regarde"):
                try:
                    import cv2

                    chaleur = carte_chaleur(modele, image_carree, classe_chosie, nom_modele)
                    coloree = cv2.applyColorMap(
                        (chaleur * 255).astype(np.uint8), cv2.COLORMAP_JET
                    )[:, :, ::-1]
                    superpose = np.clip(0.55 * image_carree + 0.45 * coloree, 0, 255).astype(np.uint8)
                    colonne_a, colonne_b = st.columns(2)
                    colonne_a.image(image_carree, caption="Pour le modèle", width=300)
                    colonne_b.image(superpose, caption="Le rouge : les endroits qui ont compté.", width=300)
                except Exception as erreur:
                    st.error(f"La carte n'a pas pu se dessiner ({type(erreur).__name__} : {erreur}).")
        else:
            st.info("Déposez une photo, ou prenez un exemple. Si ce n'est pas un paysage vu du dessus, le modèle refusera.")

    # -------------------------------------------------------------- résultats
    with onglet_resultats:
        st.subheader(f"Les tests, avec {nom_modele}")
        st.write(
            "La validation a servi à régler le modèle et à choisir les seuils. "
            "Le test interne est un bout de EuroSAT mis de côté dès le départ. "
            "Le test externe vient de UC Merced : des photos aériennes américaines, "
            "pas des images Sentinel-2. C'est le plus exigeant des trois."
        )
        met = meta["metriques"]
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

        st.markdown("**Matrice de confusion, test externe** "
                    "(lignes : la vraie classe, colonnes : la classe donnée)")
        matrice = np.array(met["test_externe"]["matrice_confusion"])
        st.markdown(tableau_markdown(
            [{"vraie classe": CLASSES_FR[i],
              **{CLASSES_FR[j]: int(matrice[i, j]) for j in range(4)}}
             for i in range(4)]
        ))

        st.subheader("Des photos un peu abîmées")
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

        st.subheader("Les probabilités sont-elles honnêtes ?")
        cal = meta["calibration"]
        st.write(
            f"En validation, l'ECE passe de {cal['ece_validation_avant']:.3f} à "
            f"{cal['ece_validation_apres']:.3f} après correction par la température "
            f"(T = {cal['temperature']:.2f}). "
            f"Sur le test externe : {cal['ece_test_externe_brute']:.3f} avant, "
            f"{cal['ece_test_externe_calibree']:.3f} après. "
            "Plus l'ECE est basse, moins le modèle annonce 90 % quand il a raison 70 % du temps."
        )

        for nom_fichier, titre in [
            ("matrices_confusion.png", "Matrices de confusion des trois jeux"),
            ("gradcam.png", "Où le modèle regarde, sur des photos du test externe"),
        ]:
            chemin_image = os.path.join(dossier, nom_fichier)
            if os.path.exists(chemin_image):
                st.image(chemin_image, caption=titre, width="stretch")

    # -------------------------------------------------------------- photos refusées
    with onglet_refus:
        st.subheader("Quand je préfère ne rien dire")
        st.write(
            f"Deux contrôles gardent la porte. La distance aux quatre classes doit rester "
            f"sous {ood['seuil_maha']:.1f}, et la confiance au-dessus de {ood['seuil_confiance']:.2f}. "
            "En validation, chaque seuil laisse passer 95 % des photos. "
            "Si un contrôle échoue, pas de classe affichée : mieux vaut un refus qu'une réponse inventée."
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

        liste_hors = [(nom, chemin) for nom, chemin in exemples() if nom.startswith("Hors domaine")]
        if liste_hors and st.button("Passer ces photos au modèle choisi"):
            colonnes = st.columns(len(liste_hors))
            for colonne, (nom, chemin) in zip(colonnes, liste_hors):
                with colonne:
                    image_ex = Image.open(chemin)
                    st.image(image_ex, caption=nom, width="stretch")
                    image_carree = en_carre(image_ex, taille)
                    _, vecteur_ex, _ = predire(modele, image_carree, temperature)
                    verdict_ex = verdict_hors_domaine(vecteur_ex, np.array([0.25, 0.25, 0.25, 0.25]), ood)
                    # La confiance n'a pas de sens sur ces photos : je ne compte que la distance.
                    st.write(f"Distance : {verdict_ex['distance']:.1f} "
                             f"({'trop loin, refusée' if verdict_ex['trop_loin'] else 'acceptée'})")

        st.caption(
            "Essayez aussi une photo de portrait, un dessin, ou une photo prise au sol : "
            "le modèle doit refuser, ce sont des photos qu'il n'a jamais apprises."
        )

    st.caption(
        "Les deux modèles sont en PyTorch (`model.safetensors` + `modele_pytorch.py` "
        "dans leur dossier). L'entraînement est dans le notebook CNN_EuroSAT_PyTorch.ipynb."
    )


if __name__ == "__main__":
    st.set_page_config(page_title="Quatre paysages vus par satellite", layout="wide")
    afficher_page()
