"""Compute CLAP HTSAT‑Tiny embeddings for a directory of audio files.

This script iterates over all supported audio files under a specified
directory, computes a 512‑dimensional embedding for each using the
LAION CLAP model, and writes the resulting matrix to ``config.yaml``'s
``embedding_file``.  A separate mapping file (``embedding_mapping.txt``)
records the order of files corresponding to rows in the embedding matrix.

Example:

    python embed_clap.py --music-dir /path/to/music

Requires that you have installed the ``laion_clap`` package and have a
GPU available (otherwise inference will fall back to CPU, which is
considerably slower).  See README for installation instructions.
"""

import argparse
import os
from pathlib import Path
from typing import Iterable, List

import numpy as np
import yaml
import soundfile as sf
import torch
from rich.progress import Progress
from laion_clap import CLAP
import sys


SUPPORTED_EXTS = {".mp3", ".flac", ".wav", ".ogg", ".m4a"}


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def find_audio_files(music_dir: Path) -> List[Path]:
    files: List[Path] = []
    for root, _, filenames in os.walk(music_dir):
        for fname in filenames:
            ext = os.path.splitext(fname)[1].lower()
            if ext in SUPPORTED_EXTS:
                files.append(Path(root) / fname)
    files.sort()
    return files


def compute_embeddings(file_list: List[Path], device: str = "cuda") -> np.ndarray:
    """Compute a CLAP embedding for each file in ``file_list``.

    If ``device`` is not available or fails, falls back to CPU.
    Returns a NumPy array of shape (n_files, 512).
    """
    try:
        model = CLAP.get_model('clap.htsat-tiny')
    except Exception as e:
        raise RuntimeError(f"Error loading CLAP model: {e}\nHave you installed laion_clap correctly?")

    # Select device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    model = model.to(device)
    embeddings = []
    with Progress() as progress:
        task = progress.add_task("Computing embeddings", total=len(file_list))
        for path in file_list:
            try:
                wav, sr = sf.read(path)
            except Exception as e:
                print(f"Warning: failed to read {path}: {e}")
                embeddings.append(np.zeros(512, dtype=np.float32))
                progress.update(task, advance=1)
                continue
            try:
                emb = model.get_audio_embedding_from_data(wav, sr)
                if isinstance(emb, torch.Tensor):
                    emb = emb.cpu().numpy()
                # The output shape is (1, 512)
                embeddings.append(emb.squeeze().astype(np.float32))
            except Exception as e:
                print(f"Warning: failed to compute embedding for {path}: {e}")
                embeddings.append(np.zeros(512, dtype=np.float32))
            progress.update(task, advance=1)
    return np.stack(embeddings, axis=0)


def save_embeddings(embeddings: np.ndarray, mapping: List[str], out_file: Path, mapping_file: Path) -> None:
    out_file.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_file, embeddings)
    with open(mapping_file, "w", encoding="utf-8") as f:
        for item in mapping:
            f.write(f"{item}\n")
    print(f"Saved embeddings to {out_file} and mapping to {mapping_file}.")


def parse_args(argv: Iterable[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute CLAP embeddings for audio files")
    parser.add_argument("--music-dir", type=Path, required=True,
                        help="Directory containing audio files")
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "config.yaml",
                        help="Path to configuration YAML")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device for CLAP inference: 'cuda' or 'cpu'")
    return parser.parse_args(argv)


def main(argv: Iterable[str]) -> None:
    args = parse_args(argv)
    cfg = load_config(str(args.config))
    embedding_path = Path(cfg.get("embedding_file"))
    mapping_path = embedding_path.with_suffix(".mapping.txt")
    # Find all audio files
    files = find_audio_files(args.music_dir)
    if not files:
        print(f"No supported audio files found in {args.music_dir}")
        return
    print(f"Found {len(files)} files. Computing embeddings on device {args.device}...")
    embeddings = compute_embeddings(files, args.device)
    # Save embeddings and mapping
    save_embeddings(embeddings, [str(p) for p in files], embedding_path, mapping_path)


if __name__ == "__main__":
    main(sys.argv[1:])