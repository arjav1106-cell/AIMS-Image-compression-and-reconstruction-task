import os
import torch
import numpy as np
import pandas as pd

from dataset    import get_loaders, load_csv, normalize, fix_orientation
from train      import run_training
from evaluate   import (plot_reconstructions, plot_error_heatmap,
                        plot_latent_operations)
from plot_losses import (plot_single_loss, plot_bottleneck_comparison,
                         plot_model_comparison_bar, plot_all_test_curves)

DEVICE      = 'cuda' if torch.cuda.is_available() else 'cpu'
TRAIN_PATH  = 'data/emnist-balanced-train.csv'
TEST_PATH   = 'data/emnist-balanced-test.csv'
BOTTLENECKS = [32, 64, 128, 256]
EPOCHS      = 30
LR          = 1e-3
BATCH_SIZE  = 128

# ─── architecture registry ───────────────────────────────────────────────────
# To add a new architecture: add one entry here. Nothing else needs to change.

def get_architecture(arch_name):
    if arch_name == 'architecture_1':
        from models.architecture_1.ann_autoencoder import (build_ann_encoder,
                                                            build_ann_decoder)
        from models.architecture_1.cnn_autoencoder import (build_cnn_encoder,
                                                            build_cnn_decoder,
                                                            forward_cnn)
    elif arch_name == 'architecture_2':
        from models.architecture_2.ann_autoencoder import (build_ann_encoder,
                                                            build_ann_decoder)
        from models.architecture_2.cnn_autoencoder import (build_cnn_encoder,
                                                            build_cnn_decoder,
                                                            forward_cnn)
    else:
        raise ValueError(f'Unknown architecture: {arch_name}')

    return build_ann_encoder, build_ann_decoder, \
           build_cnn_encoder, build_cnn_decoder, forward_cnn


# ─── training loop for one architecture ──────────────────────────────────────

def train_architecture(arch_name, train_loader, test_loader):
    plots_dir  = os.path.join('plots',        arch_name)
    models_dir = os.path.join('saved_models', arch_name)
    os.makedirs(plots_dir,  exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    build_ann_enc, build_ann_dec, \
    build_cnn_enc, build_cnn_dec, forward_cnn = get_architecture(arch_name)

    results = {}

    for bn in BOTTLENECKS:
        for mtype in ['ann', 'cnn']:
            label = f'{mtype.upper()}_bn{bn}'
            print(f'\n{"="*40}\n{arch_name}  |  Training {label}\n{"="*40}')

            if mtype == 'ann':
                enc = build_ann_enc(bn).to(DEVICE)
                dec = build_ann_dec(bn).to(DEVICE)
                fwd = None
            else:
                enc = build_cnn_enc(bn).to(DEVICE)
                dec = build_cnn_dec(bn).to(DEVICE)
                fwd = forward_cnn

            train_l, test_l = run_training(
                enc, dec, train_loader, test_loader,
                model_type=mtype, epochs=EPOCHS, lr=LR,
                device=DEVICE, forward_cnn_fn=fwd
            )
            results[label] = {'train_losses': train_l, 'test_losses': test_l}

            # ── per-model plots ──
            plot_single_loss(
                train_l, test_l, title=f'{arch_name}  {label}',
                save_path=os.path.join(plots_dir, f'{label}_loss.png')
            )
            plot_reconstructions(
                enc, dec, test_loader, mtype, n=10,
                save_path=os.path.join(plots_dir, f'{label}_recon.png')
            )
            plot_error_heatmap(
                enc, dec, test_loader, mtype, n=5,
                save_path=os.path.join(plots_dir, f'{label}_error_heatmap.png')
            )
            plot_latent_operations(
                enc, dec, test_loader, mtype, n=8, noise_std=0.5,
                save_path=os.path.join(plots_dir, f'{label}_latent_ops.png')
            )

            # ── save weights ──
            torch.save(enc.state_dict(),
                       os.path.join(models_dir, f'{label}_encoder.pth'))
            torch.save(dec.state_dict(),
                       os.path.join(models_dir, f'{label}_decoder.pth'))

    # ── comparison plots ──
    plot_bottleneck_comparison(results, model_type='ANN',
        save_path=os.path.join(plots_dir, 'ANN_bottleneck_comparison.png'))
    plot_bottleneck_comparison(results, model_type='CNN',
        save_path=os.path.join(plots_dir, 'CNN_bottleneck_comparison.png'))
    plot_model_comparison_bar(results,
        save_path=os.path.join(plots_dir, 'ANN_vs_CNN_final_loss.png'))
    plot_all_test_curves(results,
        save_path=os.path.join(plots_dir, 'all_test_curves.png'))

    print(f'\nAll plots for {arch_name} saved to {plots_dir}/')
    return results


# ─── inference on external dataset ───────────────────────────────────────────
# Call this AFTER training. Load any saved encoder+decoder by path and run
# it on a new CSV. No training happens — weights are frozen.

def run_inference_on_external(
    arch_name,
    model_type,          # 'ann' or 'cnn'
    bottleneck,
    external_csv_path,
    n_images=10
):
    """
    Loads a trained encoder+decoder from saved_models/<arch_name>/
    and runs reconstruction on external_csv_path.
    Saves plots to plots/<arch_name>/external/
    """
    ext_plots_dir = os.path.join('plots', arch_name, 'external')
    os.makedirs(ext_plots_dir, exist_ok=True)

    label      = f'{model_type.upper()}_bn{bottleneck}'
    models_dir = os.path.join('saved_models', arch_name)

    # load architecture
    build_ann_enc, build_ann_dec, \
    build_cnn_enc, build_cnn_dec, forward_cnn = get_architecture(arch_name)

    # build model and load saved weights
    if model_type == 'ann':
        enc = build_ann_enc(bottleneck)
        dec = build_ann_dec(bottleneck)
    else:
        enc = build_cnn_enc(bottleneck)
        dec = build_cnn_dec(bottleneck)

    enc.load_state_dict(torch.load(
        os.path.join(models_dir, f'{label}_encoder.pth'),
        map_location=DEVICE
    ))
    dec.load_state_dict(torch.load(
        os.path.join(models_dir, f'{label}_decoder.pth'),
        map_location=DEVICE
    ))
    enc.to(DEVICE).eval()
    dec.to(DEVICE).eval()

    # load and preprocess external data
    pixels = normalize(fix_orientation(load_csv(external_csv_path)))

    from dataset import make_loader
    ext_loader = make_loader(pixels, batch_size=128, shuffle=False)

    stem = os.path.splitext(os.path.basename(external_csv_path))[0]
    print(f'\nRunning inference: {arch_name} | {label} | dataset: {stem}')

    plot_reconstructions(
        enc, dec, ext_loader, model_type, n=n_images,
        save_path=os.path.join(ext_plots_dir, f'{label}_{stem}_recon.png')
    )
    plot_error_heatmap(
        enc, dec, ext_loader, model_type, n=5,
        save_path=os.path.join(ext_plots_dir, f'{label}_{stem}_heatmap.png')
    )
    plot_latent_operations(
        enc, dec, ext_loader, model_type, n=8, noise_std=0.5,
        save_path=os.path.join(ext_plots_dir, f'{label}_{stem}_latent_ops.png')
    )
    print(f'Inference plots saved to {ext_plots_dir}/')


# ─── entry point ─────────────────────────────────────────────────────────────

if __name__ == '__main__':

    train_loader, test_loader = get_loaders(
        TRAIN_PATH, TEST_PATH, batch_size=BATCH_SIZE
    )

    # ── train both architectures ──
    for arch in ['architecture_1', 'architecture_2']:
        train_architecture(arch, train_loader, test_loader)

    # ── inference on external dataset ──
    # Drop your new CSV into data/, then call this for whichever
    # trained model you want to evaluate. No retraining.
    #
    # Arguments: arch_name, model_type, bottleneck, csv_path
    #
    # Example — uncomment and edit to use:
    #
    # run_inference_on_external(
    #     arch_name         = 'architecture_1',
    #     model_type        = 'cnn',
    #     bottleneck        = 64,
    #     external_csv_path = 'data/external_dataset.csv'
    # )
    #
    # run_inference_on_external(
    #     arch_name         = 'architecture_2',
    #     model_type        = 'ann',
    #     bottleneck        = 32,
    #     external_csv_path = 'data/external_dataset.csv'
    # )