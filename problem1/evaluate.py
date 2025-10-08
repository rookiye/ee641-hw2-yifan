"""
Analysis and evaluation experiments for trained GAN models.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import os


def interpolation_experiment(generator, device, num_steps=8, save_path="interp.png"):
    """
    Interpolate between latent codes to generate smooth transitions.
    
    1. Sample two random latent codes z1, z2
    2. Linearly interpolate between them
    3. Generate images along the path
    """
    generator.eval()
    with torch.no_grad():
        z1 = torch.randn(1, generator.z_dim, device=device)
        z2 = torch.randn(1, generator.z_dim, device=device)
        zs = [z1 * (1 - t) + z2 * t for t in np.linspace(0, 1, num_steps)]
        imgs = [generator(z).cpu().squeeze().numpy() for z in zs]

    plt.figure(figsize=(num_steps * 1.5, 2))
    for i, img in enumerate(imgs):
        plt.subplot(1, num_steps, i + 1)
        plt.imshow((img + 1) / 2, cmap='gray')
        plt.axis("off")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Saved interpolation figure to {save_path}")


def style_consistency_experiment(conditional_generator, device, save_path="style.png"):
    """
    Test if conditional GAN maintains style across letters.
    
    1. Fix a latent code z
    2. Generate all 26 letters with same z
    3. Display results in a grid
    """
    conditional_generator.eval()
    with torch.no_grad():
        num_classes = 26
        z = torch.randn(1, conditional_generator.z_dim, device=device)
        one_hots = torch.eye(num_classes, device=device)
        imgs = conditional_generator(z.repeat(num_classes, 1), one_hots).cpu().squeeze().numpy()

    plt.figure(figsize=(15, 3))
    for i in range(num_classes):
        plt.subplot(2, 13, i + 1)
        plt.imshow((imgs[i] + 1) / 2, cmap='gray')
        plt.title(chr(65 + i))
        plt.axis("off")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Saved style consistency figure to {save_path}")


def mode_recovery_experiment(generator_checkpoints, device):
    """
    Analyze how mode collapse progresses and potentially recovers.
    Accepts any checkpoint names (e.g. best_generator.pth).
    """
    from training_dynamics import analyze_mode_coverage
    from models import Generator

    epochs, coverages = [], []
    for i, ckpt_path in enumerate(sorted(generator_checkpoints)):
        base = os.path.basename(ckpt_path)
        try:
            epoch = int(base.split('_')[-1].split('.')[0])
        except ValueError:
            epoch = (i + 1) * 10

        # Load state dict into a Generator model
        checkpoint = torch.load(ckpt_path, map_location=device)
        gen = Generator(z_dim=100).to(device)
        gen.load_state_dict(checkpoint['generator_state_dict'])

        coverage = analyze_mode_coverage(gen, device)
        epochs.append(epoch)
        coverages.append(coverage)
        print(f"{base}: mode coverage {coverage:.2f}")

    os.makedirs("results/visualizations", exist_ok=True)

    plt.figure(figsize=(6, 4))
    plt.plot(epochs, coverages, marker='o')
    plt.title("Mode Recovery Over Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Mode Coverage (0–1)")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("results/visualizations/mode_recovery.png", dpi=200)
    plt.close()
    print("Saved mode recovery plot to results/visualizations/mode_recovery.png")



if __name__ == "__main__":
    import torch
    from models import Generator

    device = torch.device('cpu')
    z_dim = 100

    # Load vanilla GAN generator
    gen = Generator(z_dim=z_dim)
    gen.load_state_dict(torch.load("results/best_generator.pth", map_location=device)['generator_state_dict'])
    gen.to(device)

    # Run experiments
    interpolation_experiment(gen, device, save_path="interp_vanilla.png")
    mode_recovery_experiment(["results/best_generator.pth"], device)

''' fixed version
if __name__ == "__main__":
    import torch
    from models import Generator

    device = torch.device('cpu')
    z_dim = 100

    # Load feature-matching GAN generator
    gen = Generator(z_dim=z_dim)
    gen.load_state_dict(torch.load("results_fixed/best_generator.pth", map_location=device)['generator_state_dict'])
    gen.to(device)

    # Run experiments
    interpolation_experiment(gen, device, save_path="interp_fixed.png")
    mode_recovery_experiment(["results_fixed/best_generator.pth"], device)

'''