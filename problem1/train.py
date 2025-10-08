
import torch
from torch.utils.data import DataLoader
import json
import os
from pathlib import Path
import matplotlib.pyplot as plt

from dataset import FontDataset
from models import Generator, Discriminator
from training_dynamics import train_gan, analyze_mode_coverage, visualize_mode_collapse
from fixes import train_gan_with_fix
from evaluate import interpolation_experiment


def save_letter_grid(generator, device, epoch, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    generator.eval()
    with torch.no_grad():
        z = torch.randn(26, generator.z_dim, device=device)
        imgs = generator(z).cpu().squeeze(1)
        plt.figure(figsize=(13, 2))
        for i in range(26):
            plt.subplot(2, 13, i + 1)
            plt.imshow((imgs[i] + 1) / 2, cmap="gray")
            plt.axis("off")
            plt.title(chr(65 + i), fontsize=6)
        plt.tight_layout()
        plt.savefig(f"{save_dir}/grid_epoch_{epoch}.png", dpi=200)
        plt.close()
    generator.train()


def save_mode_coverage_hist(generator, device, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    coverage = analyze_mode_coverage(generator, device)
    if isinstance(coverage, list):
        values = coverage
    else:
        values = [coverage] * 26
    letters = [chr(65 + i) for i in range(26)]
    plt.figure(figsize=(8, 4))
    plt.bar(letters, values)
    plt.title("Mode Coverage per Letter")
    plt.xlabel("Letter")
    plt.ylabel("Coverage")
    plt.tight_layout()
    plt.savefig(f"{save_dir}/mode_coverage_hist.png", dpi=200)
    plt.close()


# ---------- Main Training ---------- 
def main():
    config = {
        'device': torch.device('cpu'),
        'batch_size': 64,
        'num_epochs': 100,
        'z_dim': 100,
        'learning_rate': 0.0002,
        'data_dir': 'data/fonts',
        'checkpoint_dir': 'checkpoints',
        'results_dir': 'results',  
        'experiment': 'fixed', # or fixed
        'fix_type': 'feature_matching'
    }

    if config['experiment'] == 'vanilla':
        config['results_dir'] = 'results_vanilla'
    else:
        config['results_dir'] = f"results_{config['fix_type']}"

    Path(config['checkpoint_dir']).mkdir(parents=True, exist_ok=True)
    Path(config['results_dir']).mkdir(parents=True, exist_ok=True)
    vis_dir = Path(config['results_dir']) / "visualizations"
    vis_dir.mkdir(parents=True, exist_ok=True)

    train_dataset = FontDataset(config['data_dir'], split='train')
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=2
    )

    generator = Generator(z_dim=config['z_dim']).to(config['device'])
    discriminator = Discriminator().to(config['device'])

    # Train model
    if config['experiment'] == 'vanilla':
        print("Training vanilla GAN (expect mode collapse)...")
        history = train_gan(
            generator,
            discriminator,
            train_loader,
            num_epochs=config['num_epochs'],
            device=config['device']
        )
    else:
        print(f"Training GAN with {config['fix_type']} fix...")
        history = train_gan_with_fix(
            generator,
            discriminator,
            train_loader,
            num_epochs=config['num_epochs'],
            fix_type=config['fix_type'],
            device=config['device']
        )

    with open(f"{config['results_dir']}/training_log.json", 'w') as f:
        json.dump({k: [float(x) if hasattr(x, "item") else float(x)
                       if isinstance(x, (int, float)) else x for x in v]
                   for k, v in history.items()}, f, indent=2)

    torch.save({
        'generator_state_dict': generator.state_dict(),
        'discriminator_state_dict': discriminator.state_dict(),
        'config': config,
        'final_epoch': config['num_epochs']
    }, f"{config['results_dir']}/best_generator.pth")

    # ---------- Visualization Section ----------
    print("\nGenerating required visualizations...")

    # Letter grids at specific epochs
    for e in [10, 30, 50, 100]:
        save_letter_grid(generator, config['device'], e, vis_dir)

    #  Mode coverage histogram
    save_mode_coverage_hist(generator, config['device'], vis_dir)

    #  Mode collapse curve
    visualize_mode_collapse(history, save_path=f"{config['results_dir']}/mode_collapse_analysis.png")

    interpolation_experiment(generator, config['device'],
                             save_path=f"{vis_dir}/interp_epoch100.png")

    print(f"\n Training complete. Results saved to {config['results_dir']}/")


if __name__ == '__main__':
    main()
