
"""Transfert learning EuroSAT : MobileNetV2 ImageNet + tête à 4 classes (PyTorch).

L'image arrive en [0, 1], tenseur NCHW, 128 x 128 de préférence. La
normalisation ImageNet est dans le module. forward rend les logits des
4 classes, embedding rend le vecteur de 1280 cases (pooling global du
backbone) utilisé pour le refus hors domaine. Les poids, y compris ceux du
backbone, viennent du fichier model.safetensors : construire_modele()
ne télécharge rien.
"""
import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2


class EuroSATMobileNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = mobilenet_v2(weights=None).features
        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.407]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.pooling = nn.AdaptiveAvgPool2d(1)
        self.tete = nn.Sequential(
            nn.Linear(1280, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.30),
            nn.Linear(256, 4),
        )

    def _normaliser(self, image):
        return (image - self.img_mean) / self.img_std

    def embedding(self, image):
        return self.pooling(self.features(self._normaliser(image))).flatten(1)

    def troncon_fige(self, image):
        """Sortie du tronc figé (tout sauf les trois derniers blocs), pour l'affinage."""
        return self.features[:-3](self._normaliser(image))

    def logits_depuis_cartes(self, cartes):
        """Les trois derniers blocs, le pooling et la tête, à partir des cartes figées."""
        vecteur = self.pooling(self.features[-3:](cartes)).flatten(1)
        return self.tete(vecteur)

    def forward(self, image):
        return self.tete(self.embedding(image))


def construire_modele():
    return EuroSATMobileNet()
