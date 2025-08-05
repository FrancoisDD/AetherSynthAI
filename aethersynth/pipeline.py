import torch
from aethersynth.models import SynthEncoder, SynthDecoder

class AetherSynthPipeline:
    def __init__(self, input_dim, hidden_dim, output_dim):
        self.encoder = SynthEncoder(input_dim, hidden_dim)
        self.decoder = SynthDecoder(hidden_dim, output_dim)

    def train_step(self, x, y, loss_fn, optimizer):
        optimizer.zero_grad()
        latent = self.encoder(x)
        output = self.decoder(latent)
        loss = loss_fn(output, y)
        loss.backward()
        optimizer.step()
        return loss.item()

    def generate(self, x):
        with torch.no_grad():
            latent = self.encoder(x)
            return self.decoder(latent)