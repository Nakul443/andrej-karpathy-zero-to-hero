from pathlib import Path

import matplotlib.pyplot as plt
import torch


def plot_bigram(N, itos, output_path=None):
    """Plots the 27x27 bigram frequency matrix with character annotations."""
    plt.figure(figsize=(16, 16))
    plt.imshow(N, cmap="Blues")
    for i in range(27):
        for j in range(27):
            chstr = itos[i] + itos[j]
            plt.text(j, i, chstr, ha="center", va="bottom", color="gray")
            plt.text(j, i, str(N[i, j].item()), ha="center", va="top", color="gray")
    plt.axis("off")

    if output_path is None:
        output_path = Path(__file__).resolve().parent / "bigram_plot.png"

    plt.savefig(output_path, bbox_inches="tight")
    print(f"Plot saved to: {output_path}")


if __name__ == "__main__":
    names_file = Path(__file__).resolve().parent.parent / "names.txt"
    with open(names_file, "r") as f:
        words = f.read().splitlines()

    # Build vocabulary and mappings (26 letters + '.' as 0)
    chars = sorted(list(set("".join(words))))
    stoi = {s: i + 1 for i, s in enumerate(chars)}
    stoi["."] = 0
    itos = {i: s for s, i in stoi.items()}

    # 27x27 bigram count tensor
    N = torch.zeros((27, 27), dtype=torch.int32)
    for w in words:
        chs = ["."] + list(w) + ["."]
        for ch1, ch2 in zip(chs, chs[1:]):
            ix1 = stoi[ch1]
            ix2 = stoi[ch2]
            N[ix1, ix2] += 1

    # Render and save the plot
    plot_bigram(N, itos)
