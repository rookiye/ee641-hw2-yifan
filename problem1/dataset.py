"""
Dataset loader for font generation task.
"""

import torch
from torch.utils.data import Dataset
from PIL import Image
import os
import json
import numpy as np


class FontDataset(Dataset):
    def __init__(self, data_dir, split='train'):
        """
        Initialize the font dataset.
        
        Args:
            data_dir: Path to font dataset directory
            split: 'train' or 'val'
        """
        self.data_dir = data_dir
        self.split = split

        # Load metadata (setup_data.py generated metadata.json)
        metadata_path = os.path.join(data_dir, 'metadata.json')
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)

        # Key: train_samples or val_samples
        key = 'train_samples' if split == 'train' else 'val_samples'
        self.samples = metadata[key]

        self.letter_to_id = {chr(65 + i): i for i in range(26)}  # A=0 ... Z=25

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        """
        Return a sample from the dataset.

        Returns:
            image: Tensor of shape [1, 28, 28]
            letter_id: Integer 0–25 representing A–Z
        """
        sample = self.samples[idx]

        # For current dataset structure, use filename instead of path
        filename = sample.get('filename')
        if filename is None:
            raise KeyError(f"Missing 'filename' key in sample: {sample}")

        # train or val folder
        image_path = os.path.join(self.data_dir, self.split, filename)
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        # Load image and preprocess
        image = Image.open(image_path).convert('L')  # grayscale
        image = image.resize((28, 28), Image.LANCZOS)
        image_np = np.array(image, dtype=np.float32) / 255.0
        image_tensor = torch.from_numpy(image_np).unsqueeze(0)  # [1, 28, 28]

        # Get letter ID (A→0, ..., Z→25)
        letter_id = self.letter_to_id.get(sample['letter'], -1)
        if letter_id == -1:
            raise ValueError(f"Invalid letter: {sample['letter']}")

        return image_tensor, letter_id
