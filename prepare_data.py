import re

# ── Load ──────────────────────────────────────────────────────────────────────

def load_haikus(path: str) -> list[str]:
    """Return a list of haiku strings, stripping numeric headers."""
    with open(path, encoding="utf-8") as f:
        raw = f.read()

    haikus, current = [], []
    for line in raw.splitlines():
        if re.match(r"^\d+\.", line.strip()):   # e.g. "1." "23.tml" -> header
            if current:
                haikus.append("\n".join(current))
                current = []
        else:
            current.append(line)
    if current:
        haikus.append("\n".join(current))

    # strip leading/trailing blank lines inside each haiku
    return [h.strip() for h in haikus if h.strip()]


# ── Tokenizer ─────────────────────────────────────────────────────────────────

class CharTokenizer:
    def __init__(self, text: str):
        self.chars = sorted(set(text))
        self.vocab_size = len(self.chars)
        self._c2i = {c: i for i, c in enumerate(self.chars)}
        self._i2c = {i: c for c, i in self._c2i.items()}

    def encode(self, text: str) -> list[int]:
        return [self._c2i[c] for c in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(self._i2c[i] for i in ids)


# ── Training sequences ────────────────────────────────────────────────────────

def make_sequences(ids: list[int], seq_len: int = 40) -> list[tuple[list[int], int]]:
    """Sliding-window (input, target) pairs: input is seq_len tokens, target is next token."""
    return [(ids[i:i + seq_len], ids[i + seq_len])
            for i in range(len(ids) - seq_len)]


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    haikus = load_haikus("data/haikus.txt")
    corpus = "\n\n".join(haikus)          # join haikus with a blank line

    tokenizer = CharTokenizer(corpus)
    ids = tokenizer.encode(corpus)
    sequences = make_sequences(ids, seq_len=40)

    print(f"Haikus loaded    : {len(haikus)}")
    print(f"Corpus length    : {len(corpus):,} characters")
    print(f"Vocabulary size  : {tokenizer.vocab_size}")
    print(f"Vocabulary chars : {''.join(repr(c) for c in tokenizer.chars)}")
    print(f"Token IDs (first 80): {ids[:80]}")
    print(f"Training sequences   : {len(sequences):,}  (seq_len=40, target=next char)")

    # Sanity-check round-trip
    sample_ids, sample_target = sequences[0]
    print(f"\nSample input  : {tokenizer.decode(sample_ids)!r}")
    print(f"Sample target : {tokenizer.decode([sample_target])!r}")


if __name__ == "__main__":
    main()
