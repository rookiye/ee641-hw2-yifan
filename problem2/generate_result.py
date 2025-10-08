import torch
import os
import json
import numpy as np
from torch.utils.data import DataLoader
from dataset import DrumPatternDataset
from hierarchical_vae import HierarchicalDrumVAE
from analyze_latent import (
    visualize_latent_hierarchy,
    interpolate_styles,
    controllable_generation,
    fit_z_high_centroids
)
import matplotlib.pyplot as plt
from tqdm import tqdm

DEVICE = torch.device('cpu')
RESULTS_DIR = 'results'
os.makedirs(f'{RESULTS_DIR}/generated_patterns', exist_ok=True)
os.makedirs(f'{RESULTS_DIR}/latent_analysis', exist_ok=True)

print(" Loading model...")
model = HierarchicalDrumVAE(z_high_dim=4, z_low_dim=12).to(DEVICE)
model.load_state_dict(torch.load(f'{RESULTS_DIR}/best_model.pth', map_location=DEVICE))
model.eval()

print(" Loading validation data...")
val_data = DrumPatternDataset('data/drums', split='val')
val_loader = DataLoader(val_data, batch_size=32, shuffle=False)

# ---------------- Step 1 ----------------
print(" Step 1: Visualizing latent hierarchy (t-SNE)...")
fig = visualize_latent_hierarchy(model, val_loader, device=DEVICE)
fig.savefig(f'{RESULTS_DIR}/latent_analysis/tsne_z_high.png')
plt.close(fig)
print(" Saved t-SNE plot.")

# ---------------- Step 3 ----------------
print(" Step 3: Fitting z_high centroids...")
fit_z_high_centroids(model, val_loader, device=DEVICE)
print(" Fitted and stored z_high centroids.")

# ---------------- Step 4 ----------------
genre_labels = getattr(val_data, 'style_names', {0:'rock',1:'jazz',2:'hiphop',3:'electronic',4:'latin'})
print(" Step 4: Running controllable generation...")
results = controllable_generation(model, genre_labels, device=DEVICE)

# ---------------- Step 5 ----------------
print(" Step 5: Saving generated samples per genre...")
for gid, samples in tqdm(results.items(), desc="Saving samples"):
    torch.save(samples, f'{RESULTS_DIR}/generated_patterns/style_{gid}.pt')
    for i, pattern in enumerate(samples[:10]):
        fig = val_data.pattern_to_pianoroll(pattern)
        fig.savefig(f'{RESULTS_DIR}/generated_patterns/style_{gid}_{i}.png')
        plt.close(fig)
print(" Saved all genre samples.")

# ---------------- Step 6 ----------------
print(" Step 6: Style interpolation...")
pattern1, _, _ = val_data[0]
pattern2, _, _ = val_data[10]
interp = interpolate_styles(model, pattern1, pattern2, n_steps=10, device=DEVICE)
interp['fig'].savefig(f'{RESULTS_DIR}/generated_patterns/interpolation_traj.png')
plt.close(interp['fig'])
print(" Saved interpolation trajectory.")

# ---------------- Step 2 (not working, can't debug T~T) ----------------
print(" Step 2: Measuring disentanglement (NumPy version)...")
@torch.no_grad()
def fast_measure_disentanglement(model, data_loader, device=DEVICE, max_batches=3):
    z_high_all, z_low_all, y_all = [], [], []
    for i, (x, y, _) in enumerate(data_loader):
        if max_batches is not None and i >= max_batches:
            break
        x = x.to(device)
        _, _, z_low, _, _, z_high = model.encode_hierarchy(x)
        z_low_all.append(z_low.cpu().numpy())
        z_high_all.append(z_high.cpu().numpy())
        y_all.append(y.numpy())
    z_low = np.concatenate(z_low_all, axis=0)
    z_high = np.concatenate(z_high_all, axis=0)
    y = np.concatenate(y_all, axis=0)

    metrics = {}
    metrics["z_high_global_var"] = float(np.var(z_high, axis=0).mean())
    unique_y = np.unique(y)
    z_high_within, z_low_within = [], []
    for g in unique_y:
        mask = y == g
        z_high_within.append(np.var(z_high[mask], axis=0).mean())
        z_low_within.append(np.var(z_low[mask], axis=0).mean())
    metrics["z_high_within_var_mean"] = float(np.mean(z_high_within))
    metrics["z_low_within_var_mean"] = float(np.mean(z_low_within))
    metrics["num_genres"] = len(unique_y)
    metrics["num_samples_used"] = int(len(y))
    return metrics

metrics = fast_measure_disentanglement(model, val_loader, device=DEVICE)
with open(f'{RESULTS_DIR}/latent_analysis/disentanglement_metrics.json', 'w') as f:
    json.dump(metrics, f, indent=2)

print(" Saved disentanglement metrics.")
