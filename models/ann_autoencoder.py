import torch.nn as nn

def build_ann_encoder(bottleneck):
    return nn.Sequential(
        nn.Linear(784, 512),
        nn.ReLU(),
        nn.Linear(512, 256),
        nn.ReLU(),
        nn.Linear(256, bottleneck)
        # No activation here — bottleneck values can be any real number
    )

def build_ann_decoder(bottleneck):
    return nn.Sequential(
        nn.Linear(bottleneck, 256),
        nn.ReLU(),
        nn.Linear(256, 512),
        nn.ReLU(),
        nn.Linear(512, 784),
        nn.Sigmoid()    # squeezes output into [0, 1] to match normalized input
    )

def build_ann_autoencoder(bottleneck):
    encoder = build_ann_encoder(bottleneck)
    decoder = build_ann_decoder(bottleneck)
    # Combine into one sequential model
    return nn.Sequential(encoder, decoder)