"""The 6 trainable networks (+ CLIP zero-shot lives in clipzs.py).
All output one logit (glaucoma = 1). Input: 224 x 224 RGB, ImageNet normalisation."""
import torch, torch.nn as nn
import timm

MODELS = {
    "custom_cnn": None,                                  # trained from scratch (baseline)
    "resnet50": "resnet50.tv_in1k",
    "densenet121": "densenet121.tv_in1k",
    "efficientnet_b0": "efficientnet_b0.ra_in1k",
    "deit_small": "deit_small_patch16_224.fb_in1k",
    "swin_tiny": "swin_tiny_patch4_window7_224.ms_in1k",
}
FAMILY = {"custom_cnn": "cnn", "resnet50": "cnn", "densenet121": "cnn", "efficientnet_b0": "cnn",
          "deit_small": "transformer", "swin_tiny": "transformer"}
IMG = 224

# epochs / patience / warm-up (from the plan, section 7)
SCHEDULE = {"custom_cnn": (100, 15, 3), "resnet50": (50, 10, 2), "densenet121": (50, 10, 2),
            "efficientnet_b0": (60, 12, 2), "deit_small": (40, 8, 3), "swin_tiny": (40, 8, 3)}

# default hyper-parameters (Set 1 and "without Optuna" ablation); fixed before any result
DEFAULTS = {
    "custom_cnn": dict(lr=1e-3, weight_decay=1e-4, gamma=2.0, dropout=0.3, aug=0.7),
    "resnet50": dict(lr=1e-4, weight_decay=1e-4, gamma=2.0, dropout=0.2, aug=0.7),
    "densenet121": dict(lr=1e-4, weight_decay=1e-4, gamma=2.0, dropout=0.2, aug=0.7),
    "efficientnet_b0": dict(lr=3e-4, weight_decay=1e-4, gamma=2.0, dropout=0.2, aug=0.7),
    "deit_small": dict(lr=5e-5, weight_decay=0.05, gamma=2.0, dropout=0.1, aug=0.7),
    "swin_tiny": dict(lr=5e-5, weight_decay=0.05, gamma=2.0, dropout=0.1, aug=0.7),
}


class CustomCNN(nn.Module):
    """5 conv blocks (conv-BN-ReLU x2 + max-pool), global average pool, dropout, linear."""
    def __init__(self, dropout=0.3, widths=(32, 64, 128, 256, 256)):
        super().__init__()
        layers, c = [], 3
        for w in widths:
            layers += [nn.Conv2d(c, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True),
                       nn.Conv2d(w, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True),
                       nn.MaxPool2d(2)]
            c = w
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(c, 1)
        self.num_features = c

    def forward_feat(self, x):
        return self.pool(self.features(x)).flatten(1)

    def forward(self, x):
        return self.fc(self.drop(self.forward_feat(x)))


class TimmWrap(nn.Module):
    def __init__(self, name, dropout=0.2, pretrained=True):
        super().__init__()
        self.net = timm.create_model(name, pretrained=pretrained, num_classes=1, drop_rate=dropout)
        self.num_features = self.net.num_features

    def forward_feat(self, x):
        return self.net.forward_head(self.net.forward_features(x), pre_logits=True)

    def forward(self, x):
        return self.net(x)


def build_model(name, dropout=0.2, pretrained=True):
    if name == "custom_cnn":
        return CustomCNN(dropout=dropout)
    return TimmWrap(MODELS[name], dropout=dropout, pretrained=pretrained)


def gradcam_layer(model, name):
    """Target layer for Grad-CAM."""
    n = model.net if hasattr(model, "net") else model
    if name == "custom_cnn":
        return model.features[-1]
    if name == "resnet50":
        return n.layer4[-1]
    if name == "densenet121":
        return n.features.norm5
    if name == "efficientnet_b0":
        return n.conv_head
    if name == "swin_tiny":
        return n.layers[-1].blocks[-1].norm2
    if name == "deit_small":
        return n.blocks[-1].norm1
    raise KeyError(name)
