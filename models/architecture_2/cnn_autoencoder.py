import torch
import torch.nn as nn

def res_block(channels):
    return nn.Sequential(
        nn.Conv2d(channels, channels, 3, padding=1),
        nn.BatchNorm2d(channels),
        nn.ReLU(),
        nn.Conv2d(channels, channels, 3, padding=1),
        nn.BatchNorm2d(channels)
    )

def build_cnn_encoder(bottleneck):
    return nn.Sequential(
        nn.Conv2d(1, 32, 3, padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(),

        res_block(32),
        nn.MaxPool2d(2),  # 28 → 14

        nn.Conv2d(32, 64, 3, padding=1),
        nn.BatchNorm2d(64),
        nn.ReLU(),

        res_block(64),
        nn.MaxPool2d(2),  # 14 → 7

        nn.Conv2d(64, 128, 3, padding=1),
        nn.BatchNorm2d(128),
        nn.ReLU(),

        res_block(128),

        nn.Flatten(),
        nn.Linear(128 * 7 * 7, bottleneck)
    )

def build_cnn_decoder(bottleneck):
    return nn.Sequential(
        nn.Linear(bottleneck, 128 * 7 * 7),
        nn.ReLU(),
        nn.Unflatten(1, (128, 7, 7)),

        nn.ConvTranspose2d(128, 64, 2, stride=2),
        nn.BatchNorm2d(64),
        nn.ReLU(),

        res_block(64),

        nn.ConvTranspose2d(64, 32, 2, stride=2),
        nn.BatchNorm2d(32),
        nn.ReLU(),

        res_block(32),

        nn.Conv2d(32, 1, 3, padding=1),
        nn.Sigmoid()
    )

def forward_cnn(encoder, decoder, x):
    x = x.view(-1, 1, 28, 28)

    # Encoder with residuals
    for layer in encoder:
        if isinstance(layer, nn.Sequential) and isinstance(layer[0], nn.Conv2d):
            identity = x
            out = layer(x)
            x = nn.ReLU()(out + identity)  # skip connection
        else:
            x = layer(x)

    z = x

    # Decoder with residuals
    for layer in decoder:
        if isinstance(layer, nn.Sequential) and isinstance(layer[0], nn.Conv2d):
            identity = z
            out = layer(z)
            z = nn.ReLU()(out + identity)
        else:
            z = layer(z)

    return z.view(-1, 784)