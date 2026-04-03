import torch
import torch.nn as nn

def build_cnn_encoder(bottleneck):
    return nn.Sequential(
        nn.Conv2d(1, 16, kernel_size=3, padding=1),   # 1×28×28 → 16×28×28
        nn.ReLU(),
        nn.MaxPool2d(2, 2),                            # 16×28×28 → 16×14×14
        nn.Conv2d(16, 32, kernel_size=3, padding=1),  # 16×14×14 → 32×14×14
        nn.ReLU(),
        nn.MaxPool2d(2, 2),                            # 32×14×14 → 32×7×7
        nn.Flatten(),                                  # 32×7×7 = 1568
        nn.Linear(1568, bottleneck)
    )

def build_cnn_decoder(bottleneck):
    return nn.Sequential(
        nn.Linear(bottleneck, 1568),
        nn.ReLU(),
        nn.Unflatten(1, (32, 7, 7)),                            # → 32×7×7
        nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2),   # → 16×14×14
        nn.ReLU(),
        nn.ConvTranspose2d(16, 1, kernel_size=2, stride=2),    # → 1×28×28
        nn.Sigmoid()
    )

def forward_cnn(encoder, decoder, x):
    # x arrives as flat (batch, 784) — reshape for conv layers
    x = x.view(-1, 1, 28, 28)
    z = encoder(x)
    out = decoder(z)
    return out.view(-1, 784)   # flatten back for MSELoss