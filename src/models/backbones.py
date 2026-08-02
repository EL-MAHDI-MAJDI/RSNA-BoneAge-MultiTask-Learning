import torch.nn as nn
from torchvision import models


def get_backbone(name, pretrained=True):

    name = name.lower()

    if name == "vgg16":

        model = models.vgg16(
            weights=models.VGG16_Weights.DEFAULT if pretrained else None
        )

        features = model.classifier[0].in_features

        model.classifier = nn.Identity()

    elif name == "resnet50":

        model = models.resnet50(
            weights=models.ResNet50_Weights.DEFAULT if pretrained else None
        )

        features = model.fc.in_features

        model.fc = nn.Identity()

    elif name == "densenet121":

        model = models.densenet121(
            weights=models.DenseNet121_Weights.DEFAULT if pretrained else None
        )

        features = model.classifier.in_features

        model.classifier = nn.Identity()

    elif name == "inceptionv3":

        # Bypass du bug torchvision : initialiser sans aux_logits puis charger les poids
        model = models.inception_v3(
            weights=None,
            aux_logits=False
        )

        if pretrained:
            weights = models.Inception_V3_Weights.DEFAULT
            model.load_state_dict(weights.get_state_dict(progress=True), strict=False)

        features = model.fc.in_features

        model.fc = nn.Identity()

    else:
        raise ValueError(
            "Backbone not supported"
        )

    return model, features
