"""Build a FAISS index from CLAP embeddings.

After computing CLAP embeddings (via ``embed_clap.py``), run this script
to construct an inner-product (cosine similarity) index for fast
nearest‑neighbour search.  The index is saved to the path specified
by ``faiss_index_file`` in ``config.yaml``.

Usage:

    python build_faiss_index.py

Optionally specify a device (``--device cuda``) to build the index on
GPU for faster construction (GPU resources are freed immediately after
saving).  On CPU, building the index is usually fast enough for up to
hundreds of thousands of vectors.
"""

import argparse
from pathlib import Path
from typing import Iterable

import numpy as np
import yaml
import faiss
import sys


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_index(emb_path: Path, index_path: Path, device: str = "cpu") -> None:
    embeddings = np.load(emb_path)
    n, d = embeddings.shape
    print(f"Loaded embeddings: {n} vectors of dimension {d}")
    # Normalize for cosine similarity (since IndexFlatIP uses inner product)
    faiss.normalize_L2(embeddings)
    if device == "cuda":
        res = faiss.StandardGpuResources()
        flat_config = faiss.GpuIndexFlatConfig()
        flat_config.useFloat16 = True
        flat_config.device = 0
        index = faiss.GpuIndexFlatIP(res, d, flat_config)
    else:
        index = faiss.IndexFlatIP(d)
    index.add(embeddings)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_path))
    print(f"Saved FAISS index to {index_path}")


def main(argv: Iterable[str]) -> None:
    parser = argparse.ArgumentParser(description="Build a FAISS index from embeddings")
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "config.yaml",
                        help="Path to configuration YAML")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"],
                        help="Device to build index (requires faiss-gpu)")
    args = parser.parse_args(argv)
    cfg = load_config(str(args.config))
    emb_path = Path(cfg.get("embedding_file"))
    index_path = Path(cfg.get("faiss_index_file"))
    build_index(emb_path, index_path, args.device)


if __name__ == "__main__":
    main(sys.argv[1:])