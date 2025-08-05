import torch
from sklearn.preprocessing import MinMaxScaler
import numpy as np

def normalize_data(data):
    scaler = MinMaxScaler()
    return torch.tensor(scaler.fit_transform(data), dtype=torch.float32)

def generate_synthetic_data(samples=100, features=10):
    return torch.randn(samples, features)