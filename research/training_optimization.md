# Speeding up training
- Use length bucketing so that many of the pairs within a batch have similar length. This avoids mixing long and short pairs within a batch, and wasting a lot of time adding padding to the short pairs to match the length of the longest pair
- Compile the model with torch.compile

# Gradient Accumulation
- Implement gradient accumulation, so that a larger model can be trained on my local GPU
    - Current model size (50M params) is very close to using all available VRAM in training
    - Gradient accumulation allows expanding model size to ~150M parameters and still run on my 4070 12GB VRAM

