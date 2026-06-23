import os

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


class VolumeDataset(Dataset):
    """Loads training volumes stored as HDF5 or NumPy arrays."""

    def __init__(self, train, data_path_train, data_path_validation, **kwargs):
        data_path = data_path_train if train else data_path_validation
        if not data_path:
            raise ValueError("A valid data path is required for the selected split.")

        self.samples = []
        for entry in os.scandir(data_path):
            if entry.is_file():
                self.samples.append(entry.path)

        if not self.samples:
            raise ValueError(f"No input volumes were found in: {data_path}")

    def load_volume(self, path):
        extension = os.path.splitext(path)[-1].lower()
        if extension == ".npy":
            volume = np.load(path).astype(np.float32)
        else:
            with h5py.File(path, "r") as handle:
                volume = handle["volume_0"][()]
        return torch.tensor(volume)

    def __getitem__(self, index):
        volume = self.load_volume(self.samples[index])
        return torch.squeeze(volume, dim=0).cpu().numpy()

    def __len__(self):
        return len(self.samples)
