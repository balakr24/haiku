import random
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from prepare_data import load_haikus, CharTokenizer, make_sequences

# ── Dataset ───────────────────────────────────────────────────────────────────

class HaikuDataset(Dataset):
    def __init__(self, sequences: list[tuple[list[int], int]]):
        self.x = torch.tensor([s[0] for s in sequences], dtype=torch.long)
        self.y = torch.tensor([s[1] for s in sequences], dtype=torch.long)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


# ── Model ─────────────────────────────────────────────────────────────────────

class CharLM(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int, num_layers: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers,
                            batch_first=True, dropout=0.3 if num_layers > 1 else 0.0)
        self.head = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, hidden=None):
        x = self.embedding(x)           # (B, T, E)
        out, hidden = self.lstm(x, hidden)  # (B, T, H)
        logits = self.head(out)         # (B, T, V)
        return logits, hidden


# ── Generation ────────────────────────────────────────────────────────────────

@torch.no_grad()
def generate(model: CharLM, tokenizer: CharTokenizer, prompt: str,
             max_new_chars: int = 200, temperature: float = 0.8,
             device: str = "cpu") -> str:
    model.eval()
    ids = tokenizer.encode(prompt)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    hidden = None
    generated = list(prompt)

    # warm up hidden state on the prompt, keep only last step's output
    logits, hidden = model(x, hidden)

    for _ in range(max_new_chars):
        # sample from the distribution over the last token
        last_logits = logits[0, -1] / temperature
        probs = torch.softmax(last_logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1).item()
        generated.append(tokenizer.decode([next_id]))

        # feed single new token
        x = torch.tensor([[next_id]], dtype=torch.long, device=device)
        logits, hidden = model(x, hidden)

    return "".join(generated)


# ── Training ──────────────────────────────────────────────────────────────────

def train(
    data_path: str = "data/haikus.txt",
    seq_len: int = 40,
    embed_dim: int = 64,
    hidden_dim: int = 256,
    num_layers: int = 2,
    batch_size: int = 64,
    epochs: int = 50,
    lr: float = 3e-3,
    device: str = "cpu",
):
    # -- data
    haikus = load_haikus(data_path)
    corpus = "\n\n".join(haikus)
    tokenizer = CharTokenizer(corpus)
    ids = tokenizer.encode(corpus)
    sequences = make_sequences(ids, seq_len)

    dataset = HaikuDataset(sequences)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    print(f"Corpus : {len(corpus):,} chars | Vocab : {tokenizer.vocab_size} | "
          f"Sequences : {len(sequences):,}")

    # -- model
    model = CharLM(tokenizer.vocab_size, embed_dim, hidden_dim, num_layers).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model  : {total_params:,} parameters\n")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    # -- loop
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0

        for x_batch, y_batch in loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)

            logits, _ = model(x_batch)          # (B, T, V)
            # predict next char from last position only
            loss = criterion(logits[:, -1, :], y_batch)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()

        scheduler.step()
        avg_loss = total_loss / len(loader)

        if epoch % 10 == 0:
            print(f"Epoch {epoch:3d}/{epochs}  loss={avg_loss:.4f}")

    print()

    # -- sample generation
    prompts = ["An old", "Winter", "The moon"]
    for prompt in prompts:
        text = generate(model, tokenizer, prompt, max_new_chars=120,
                        temperature=0.8, device=device)
        print(f"--- prompt: {prompt!r} ---")
        print(text)
        print()

    return model, tokenizer


if __name__ == "__main__":
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Device : {device}\n")
    train(device=device)
