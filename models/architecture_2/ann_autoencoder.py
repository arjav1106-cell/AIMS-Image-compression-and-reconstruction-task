import torch.nn as nn

import torch.nn as nn

def build_ann_encoder(bottleneck):
    return nn.Sequential(
        nn.Linear(784, 512),
        nn.BatchNorm1d(512),
        nn.ReLU(),
        nn.Dropout(0.2),

        nn.Linear(512, 256),
        nn.BatchNorm1d(256),
        nn.ReLU(),
        nn.Dropout(0.2),

        nn.Linear(256, 128),
        nn.BatchNorm1d(128),
        nn.ReLU(),

        nn.Linear(128, 64),
        nn.ReLU(),

        nn.Linear(64, bottleneck)  # latent space
    )

def build_ann_decoder(bottleneck):
    return nn.Sequential(
        nn.Linear(bottleneck, 64),
        nn.ReLU(),

        nn.Linear(64, 128),
        nn.BatchNorm1d(128),
        nn.ReLU(),

        nn.Linear(128, 256),
        nn.BatchNorm1d(256),
        nn.ReLU(),
        nn.Dropout(0.2),

        nn.Linear(256, 512),
        nn.BatchNorm1d(512),
        nn.ReLU(),
        nn.Dropout(0.2),

        nn.Linear(512, 784),
        nn.Sigmoid()
    )

def build_ann_autoencoder(bottleneck):
    encoder = build_ann_encoder(bottleneck)
    decoder = build_ann_decoder(bottleneck)
    # Combine into one sequential model
    return nn.Sequential(encoder, decoder)