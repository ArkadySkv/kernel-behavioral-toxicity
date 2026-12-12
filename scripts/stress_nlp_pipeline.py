#!/usr/bin/env python3
"""
scripts/stress_nlp_pipeline.py
Simulates a heavy NLP Transformer training pipeline.
Generates random tensors (acting as batches of embeddings) and runs
forward/backward passes on CPU to maximize memory allocation (RAM) and
scheduler contention (context switches), mimicking a 50GB dataset run.
"""
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import sys

def main(duration_sec=600, batch_size=128, seq_len=512, hidden_dim=1024):
    print(f"[STRESS] Starting NLP simulation: duration={duration_sec}s, batch={batch_size}, seq={seq_len}")
    
    # Simulate a vocabulary of 50,000 tokens and a huge embedding layer
    vocab_size = 50000
    model = nn.Sequential(
        nn.Embedding(vocab_size, hidden_dim),
        nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=8, dim_feedforward=2048, batch_first=True),
        nn.Flatten(),
        nn.Linear(hidden_dim * seq_len, 2)
    )
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    # Create a "fake" dataset that constantly allocates new tensors (simulates 50GB data)
    # We only keep one batch in memory at a time to avoid OOM, but the alloc/dealloc
    # will heavily hammer the kernel's memory allocator (mmap/brk).
    def data_generator():
        while True:
            # Random token IDs
            x = torch.randint(0, vocab_size, (batch_size, seq_len))
            y = torch.randint(0, 2, (batch_size,))
            yield x, y

    gen = data_generator()
    start_time = time.time()
    steps = 0
    
    while time.time() - start_time < duration_sec:
        x, y = next(gen)
        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        steps += 1
        
        if steps % 10 == 0:
            elapsed = time.time() - start_time
            print(f"[STRESS] Step {steps} | Loss: {loss.item():.4f} | Elapsed: {elapsed:.1f}s")

    print(f"[STRESS] Finished {steps} steps. Load generated.")

if __name__ == "__main__":
    try:
        import torch
    except ImportError:
        print("[ERROR] PyTorch is required: pip install torch")
        sys.exit(1)
    main()
