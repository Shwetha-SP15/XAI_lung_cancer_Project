import torch
import torch.nn as nn
import torchvision.models as models

def get_resnet18_binary(pretrained=False):
    model = models.resnet18(pretrained=pretrained)
    # adapt first conv to accept 1 channel instead of 3
    conv1 = model.conv1
    model.conv1 = nn.Conv2d(1, conv1.out_channels, kernel_size=conv1.kernel_size,
                            stride=conv1.stride, padding=conv1.padding, bias=conv1.bias)
    # replace final fc to single output (logit)
    model.fc = nn.Linear(model.fc.in_features, 1)
    return model
