import torch
import torch.nn as nn

class Generator(nn.Module):
    def __init__(self, z_dim=100, conditional=False, num_classes=26):
        super().__init__()
        self.z_dim = z_dim
        self.conditional = conditional
        input_dim = z_dim + (num_classes if conditional else 0)

        self.project = nn.Sequential(
            nn.Linear(input_dim, 128 * 7 * 7),
            nn.BatchNorm1d(128 * 7 * 7),
            nn.ReLU(True)
        )

        self.main = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),  # 7x7 -> 14x14
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.ConvTranspose2d(64, 1, 4, stride=2, padding=1),    # 14x14 -> 28x28
            nn.Tanh()
        )

    def forward(self, z, class_label=None):
        if self.conditional and class_label is not None:
            z = torch.cat([z, class_label], dim=1)
        out = self.project(z)
        out = out.view(-1, 128, 7, 7)
        img = self.main(out)
        return img


class Discriminator(nn.Module):
    def __init__(self, conditional=False, num_classes=26):
        super().__init__()
        self.conditional = conditional
        self.features = nn.Sequential(
            nn.Conv2d(1, 64, 4, stride=2, padding=1),   # 28x28 -> 14x14
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(0.25),
            nn.Conv2d(64, 128, 4, stride=2, padding=1), # 14x14 -> 7x7
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(0.25),
            nn.Conv2d(128, 256, 4, stride=2, padding=1), # 7x7 -> 3x3
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(0.25)
        )

        feature_dim = 256 * 3 * 3
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim + (num_classes if conditional else 0), 1),
            nn.Sigmoid()
        )

    def forward(self, img, class_label=None):
        x = self.features(img)
        x = x.view(x.size(0), -1)
        if self.conditional and class_label is not None:
            x = torch.cat([x, class_label], dim=1)
        validity = self.classifier(x)
        return validity
