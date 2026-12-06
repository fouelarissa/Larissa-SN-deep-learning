# -*- coding: utf-8 -*-
"""Préparation commune aux deux modèles.

Ce fichier sert pour le CNN monté de zéro comme pour le transfert learning :
même inventaire des images, même découpage train / validation / test,
mêmes augmentations. Comme ça, les deux modèles sont jugés sur exactement
les mêmes photos.

Les images d'entraînement sont dans le dossier ``data`` à côté du projet.
Je ne les recopiais pas : je garde le chemin de chaque fichier dans un
manifeste, et le découpage se fait dedans.
"""
import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

# Les quatre classes que j'ai gardées de EuroSAT, dans cet ordre.
CLASSES = ["AnnualCrop", "Forest", "HerbaceousVegetation", "Highway"]

# Le nom que j'affiche dans l'application.
CLASSES_FR = {
    "AnnualCrop": "Cultures annuelles",
    "Forest": "Forêt",
    "HerbaceousVegetation": "Végétation herbacée",
    "Highway": "Autoroute",
}

SEED = 42


def trouver_donnees():
    """Je cherche le dossier ``data`` à partir du dossier du projet."""
    ici = os.path.dirname(os.path.abspath(__file__))
    candidats = [
        os.path.join(ici, "data"),
        os.path.join(ici, "..", "data"),
        os.path.join(ici, "..", "..", "data"),
        r"D:\SN Larissa deep learning\data",
    ]
    for candidat in candidats:
        candidat = os.path.normpath(candidat)
        if os.path.isdir(candidat) and all(
            os.path.isdir(os.path.join(candidat, c)) for c in CLASSES
        ):
            return candidat
    raise FileNotFoundError(
        "Je ne trouve pas le dossier data avec les 4 classes. "
        f"Candidats essayés : {candidats}"
    )


def lister_images(racine):
    """Tous les chemins et leurs étiquettes, classe par classe."""
    chemins, etiquettes = [], []
    for indice, classe in enumerate(CLASSES):
        dossier = os.path.join(racine, classe)
        fichiers = sorted(
            f for f in os.listdir(dossier)
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".tif", ".tiff"))
        )
        for nom in fichiers:
            chemins.append(os.path.join(dossier, nom))
            etiquettes.append(indice)
    return chemins, np.array(etiquettes)


def decoupage(chemins, etiquettes, seed=SEED):
    """Découpage 70 / 15 / 15, stratifié.

    Je mélange les images de chaque classe avec la graine 42, puis je coupe :
    70 % pour apprendre, 15 % pour régler le modèle et choisir les seuils,
    15 % pour le test interne, que je ne regarde qu'à la fin.
    """
    rng = np.random.default_rng(seed)
    lignes = []
    for classe in range(len(CLASSES)):
        positions = np.where(etiquettes == classe)[0]
        ordre = rng.permutation(positions)
        n = len(ordre)
        n_train = int(round(n * 0.70))
        n_val = int(round(n * 0.15))
        groupes = [
            ("train", ordre[:n_train]),
            ("validation", ordre[n_train:n_train + n_val]),
            ("test", ordre[n_train + n_val:]),
        ]
        for nom_groupe, positions_groupe in groupes:
            for p in positions_groupe:
                lignes.append(
                    {
                        "chemin": chemins[p],
                        "fichier": os.path.basename(chemins[p]),
                        "classe": CLASSES[classe],
                        "label": int(classe),
                        "groupe": nom_groupe,
                    }
                )
    return lignes


def statistiques_images(chemins):
    """Taille des images et moyenne / écart-type par canal, sur tout le jeu."""
    tailles = {}
    somme = np.zeros(3, dtype=np.float64)
    somme_carre = np.zeros(3, dtype=np.float64)
    nombre_pixels = 0
    for chemin in chemins:
        with Image.open(chemin) as im:
            im = im.convert("RGB")
            tailles[im.size] = tailles.get(im.size, 0) + 1
            tableau = np.asarray(im).astype(np.float64) / 255.0
        somme += tableau.reshape(-1, 3).sum(axis=0)
        somme_carre += (tableau.reshape(-1, 3) ** 2).sum(axis=0)
        nombre_pixels += tableau.shape[0] * tableau.shape[1]
    moyenne = somme / nombre_pixels
    variance = somme_carre / nombre_pixels - moyenne ** 2
    ecart_type = np.sqrt(np.maximum(variance, 0.0))
    return {
        "tailles": {f"{l}x{h}": n for (l, h), n in sorted(tailles.items())},
        "moyenne_rgb_0_1": [round(float(v), 4) for v in moyenne],
        "ecart_type_rgb_0_1": [round(float(v), 4) for v in ecart_type],
    }


class TournerParQuart:
    """Rotation d'un quart de tour au hasard. Photo vue du dessus : ça ne
    change pas l'étiquette, et ça évite les coins noirs d'une vraie rotation."""

    def __call__(self, image):
        k = np.random.randint(0, 4)
        if k == 0:
            return image
        if k == 1:
            return image.transpose(Image.ROTATE_90)
        if k == 2:
            return image.transpose(Image.ROTATE_180)
        return image.transpose(Image.ROTATE_270)


def transforms_entrainement(taille):
    """Ce que je fais subir aux photos d'entraînement.

    Les photos sont vues du dessus : je peux les retourner dans tous les sens
    sans changer ce qu'elles montrent. J'ajoute de petits changements de
    couleur et de cadrage, comme on en voit d'une prise à l'autre.
    Le tenseur reste dans [0, 1] : la normalisation se fait dans le modèle.
    """
    return transforms.Compose(
        [
            transforms.Resize((taille, taille)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            TournerParQuart(),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
            transforms.ToTensor(),
        ]
    )


def transforms_evaluation(taille):
    """Pour valider et tester, je ne change rien à part la taille."""
    return transforms.Compose(
        [transforms.Resize((taille, taille)), transforms.ToTensor()]
    )


class ImagesParManifeste(Dataset):
    """Lit les images à partir des lignes du manifeste de découpage."""

    def __init__(self, lignes, transformation=None):
        self.lignes = list(lignes)
        self.transformation = transformation

    def __len__(self):
        return len(self.lignes)

    def __getitem__(self, indice):
        ligne = self.lignes[indice]
        with Image.open(ligne["chemin"]) as im:
            image = im.convert("RGB")
        if self.transformation is not None:
            image = self.transformation(image)
        return image, int(ligne["label"])


def empreinte_grossiere(chemin, taille=16):
    """Petite signature d'image (16x16 niveaux de gris) pour vérifier qu'un
    jeu externe ne contient pas les mêmes photos que le jeu d'entraînement."""
    with Image.open(chemin) as im:
        petite = im.convert("L").resize((taille, taille))
    return np.asarray(petite).tobytes()


def vers_tenseur(image_pil, taille):
    """Image PIL quelconque -> tenseur [0, 1] de la taille attendue.

    Je garde le rapport largeur/hauteur : je complète les bords par symétrie
    plutôt que d'étirer l'image.
    """
    largeur, hauteur = image_pil.size
    im = np.asarray(image_pil.convert("RGB"))
    echelle = min(taille / largeur, taille / hauteur)
    nouvelle_l = max(1, round(largeur * echelle))
    nouvelle_h = max(1, round(hauteur * echelle))
    image = Image.fromarray(im).resize((nouvelle_l, nouvelle_h), getattr(Image, "Resampling", Image).BILINEAR)
    im = np.asarray(image)
    haut = (taille - nouvelle_h) // 2
    gauche = (taille - nouvelle_l) // 2
    im = np.pad(
        im,
        ((haut, taille - nouvelle_h - haut), (gauche, taille - nouvelle_l - gauche), (0, 0)),
        mode="reflect",
    )
    tenseur = torch.from_numpy(np.ascontiguousarray(im.transpose(2, 0, 1))).float() / 255.0
    return tenseur[None]


class JeuModifie(Dataset):
    """Des images auxquelles j'ai touché, pour voir si le modèle tient.

    Je la mets ici plutôt que dans le notebook : sous Windows, les données
    sont envoyées aux processus de chargement dans un format qui a besoin
    de retrouver la classe par son nom de module.
    """

    def __init__(self, lignes, taille, modification):
        self.lignes = list(lignes)
        self.taille = taille
        self.modification = modification

    def __len__(self):
        return len(self.lignes)

    def __getitem__(self, indice):
        ligne = self.lignes[indice]
        with Image.open(ligne["chemin"]) as im:
            image = im.convert("RGB")
        tableau = np.asarray(image).astype(np.float32)
        m = self.modification
        if m == "luminosite_basse":
            tableau = tableau * 0.70
        elif m == "luminosite_haute":
            tableau = tableau * 1.35
        elif m == "contraste_bas":
            tableau = tableau.mean() + (tableau - tableau.mean()) * 0.70
        elif m == "contraste_haut":
            tableau = tableau.mean() + (tableau - tableau.mean()) * 1.35
        elif m == "bruit":
            rng = np.random.default_rng(1000 + indice)
            tableau = tableau + rng.normal(0, 15, tableau.shape).astype(np.float32)
        elif m == "flou":
            from PIL import ImageFilter

            image = image.filter(ImageFilter.GaussianBlur(radius=1.5))
            tableau = np.asarray(image).astype(np.float32)
        elif m == "gris":
            gris = tableau.mean(axis=2, keepdims=True)
            tableau = np.repeat(gris, 3, axis=2)
        image = Image.fromarray(np.clip(tableau, 0, 255).astype(np.uint8))
        return transforms_evaluation(self.taille)(image), int(ligne["label"])


MODIFICATIONS = [
    "propre", "luminosite_basse", "luminosite_haute", "contraste_bas",
    "contraste_haut", "bruit", "flou", "gris",
]


def letterbox(image_pil, taille):
    """La même chose en tableau 128x128x3, pour l'affichage dans l'application."""
    largeur, hauteur = image_pil.size
    im = np.asarray(image_pil.convert("RGB"))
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
