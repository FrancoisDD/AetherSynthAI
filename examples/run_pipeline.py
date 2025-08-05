import torch
from torch import nn, optim
from aethersynth.pipeline import AetherSynthPipeline
from aethersynth.utils import generate_synthetic_data

input_dim = 20
hidden_dim = 64
output_dim = 20

pipeline = AetherSynthPipeline(input_dim, hidden_dim, output_dim)
loss_fn = nn.MSELoss()
optimizer = optim.Adam(list(pipeline.encoder.parameters()) + list(pipeline.decoder.parameters()), lr=0.001)

x = generate_synthetic_data(256, input_dim)
y = x.clone()

for epoch in range(20):
    loss = pipeline.train_step(x, y, loss_fn, optimizer)
    print(f"Epoch {epoch+1}, Loss: {loss}")

generated = pipeline.generate(x[:5])
print("Generated Output Sample:", generated)