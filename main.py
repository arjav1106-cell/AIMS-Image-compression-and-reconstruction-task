import os
import torch
from dataset      import get_loaders, load_csv, normalize, fix_orientation
from train        import run_training
from evaluate     import (plot_reconstructions, plot_error_heatmap,
                           plot_latent_space_with_labels)
from plot_losses  import (plot_single_loss, plot_bottleneck_comparison,
                           plot_model_comparison_bar, plot_all_test_curves)

from models.ann_autoencoder import build_ann_encoder, build_ann_decoder
from models.cnn_autoencoder import build_cnn_encoder, build_cnn_decoder

os.makedirs('plots', exist_ok=True)
os.makedirs('saved_models', exist_ok=True)

TRAIN_PATH = 'data/emnist-balanced-train.csv'
TEST_PATH  = 'data/emnist-balanced-test.csv'
DEVICE     = 'cuda' if torch.cuda.is_available() else 'cpu'

train_loader, test_loader = get_loaders(TRAIN_PATH, TEST_PATH, batch_size=128)

# Load raw pixels+labels separately for latent space coloring
raw_pixels_test = normalize(fix_orientation(load_csv(TEST_PATH)))
import pandas as pd, numpy as np
raw_labels_test = pd.read_csv(TEST_PATH, header=None).iloc[:, 0].values

results = {}
BOTTLENECKS = [16, 32, 64, 128]

for bn in BOTTLENECKS:
    for mtype in ['ann', 'cnn']:
        label = f"{mtype.upper()}_bn{bn}"
        print(f"\n{'='*40}\nTraining {label}\n{'='*40}")

        if mtype == 'ann':
            enc = build_ann_encoder(bn).to(DEVICE)
            dec = build_ann_decoder(bn).to(DEVICE)
        else:
            enc = build_cnn_encoder(bn).to(DEVICE)
            dec = build_cnn_decoder(bn).to(DEVICE)

        train_l, test_l = run_training(
            enc, dec, train_loader, test_loader,
            model_type=mtype, epochs=30, lr=1e-3, device=DEVICE
        )
        results[label] = {'train_losses': train_l, 'test_losses': test_l}

        # ── per-model plots ──
        plot_single_loss(
            train_l, test_l, title=label,
            save_path=f'plots/{label}_loss.png'
        )
        plot_reconstructions(
            enc, dec, test_loader, mtype, n=10,
            save_path=f'plots/{label}_recon.png'
        )
        plot_error_heatmap(
            enc, dec, test_loader, mtype, n=5,
            save_path=f'plots/{label}_error_heatmap.png'
        )
        plot_latent_space_with_labels(
            enc, raw_pixels_test, raw_labels_test, mtype,
            method='pca', max_samples=2000,
            save_path=f'plots/{label}_latent_pca.png'
        )

        # Save weights
        torch.save(enc.state_dict(), f'saved_models/{label}_encoder.pth')
        torch.save(dec.state_dict(), f'saved_models/{label}_decoder.pth')

# ── comparison plots (after all runs) ──
plot_bottleneck_comparison(results, model_type='ANN',
                            save_path='plots/ANN_bottleneck_comparison.png')
plot_bottleneck_comparison(results, model_type='CNN',
                            save_path='plots/CNN_bottleneck_comparison.png')
plot_model_comparison_bar(results,
                           save_path='plots/ANN_vs_CNN_final_loss.png')
plot_all_test_curves(results,
                      save_path='plots/all_test_curves.png')

print('\nAll plots saved to plots/')