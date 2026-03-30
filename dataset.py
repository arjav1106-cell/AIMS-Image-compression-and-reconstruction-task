# dataset.py  — no classes, only functions

import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader

def load_csv(path):
    df = pd.read_csv(path, header=None)
    pixels = df.iloc[:, 1:].values.astype(np.float32)   # drop label column
    return pixels

def fix_orientation(pixels):
    # EMNIST CSV stores images rotated 90° CW + mirrored — fix every sample
    fixed = []
    for row in pixels:
        img = row.reshape(28, 28)
        img = np.rot90(img, k=3)
        img = np.fliplr(img)
        fixed.append(img.flatten())
    return np.array(fixed)

def normalize(pixels):
    return pixels / 255.0

def make_loader(pixels, batch_size, shuffle):
    tensor = torch.tensor(pixels, dtype=torch.float32)
    dataset = TensorDataset(tensor, tensor)   # input == target
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

def get_loaders(train_path, test_path, batch_size=128):
    train_pixels = normalize(fix_orientation(load_csv(train_path)))
    test_pixels  = normalize(fix_orientation(load_csv(test_path)))
    train_loader = make_loader(train_pixels, batch_size, shuffle=True)
    test_loader  = make_loader(test_pixels,  batch_size, shuffle=False)
    return train_loader, test_loader