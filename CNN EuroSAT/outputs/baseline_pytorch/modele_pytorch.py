
"""CNN EuroSAT monté de zéro (PyTorch).

L'image arrive en [0, 1], tenseur NCHW. La normalisation est dans le module.
forward rend les logits des 4 classes, embedding rend le vecteur de 192 cases
utilisé pour le refus des images hors domaine.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class EuroSATCNN(nn.Module):
    def __init__(self, moyenne=(0.3488, 0.3722, 0.3921), ecart_type=(0.2145, 0.1321, 0.1062)):
        super().__init__()
        self.register_buffer("img_mean", torch.tensor(moyenne, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor(ecart_type, dtype=torch.float32).view(1, 3, 1, 1))

        def bloc(entree, sortie):
            return nn.Sequential(
                nn.Conv2d(entree, sortie, 3, padding=1, bias=False),
                nn.BatchNorm2d(sortie),
                nn.ReLU(inplace=True),
            )

        self.bloc1 = bloc(3, 32)
        self.bloc2 = bloc(32, 64)
        self.bloc3 = bloc(64, 128)
        self.bloc4 = bloc(128, 192)
        self.pool = nn.MaxPool2d(2)
        self.tete = nn.Sequential(
            nn.Dropout(0.35),
            nn.Linear(192, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.35),
            nn.Linear(128, 4),
        )

    def embedding(self, image):
        x = (image - self.img_mean) / self.img_std
        x = self.pool(self.bloc1(x))    # 64 -> 32
        x = self.pool(self.bloc2(x))    # 32 -> 16
        x = self.pool(self.bloc3(x))    # 16 -> 8
        x = self.bloc4(x)               # 8, 192 canaux
        return F.adaptive_avg_pool2d(x, 1).flatten(1)

    def forward(self, image):
        return self.tete(self.embedding(image))


def construire_modele():
    return EuroSATCNN()
