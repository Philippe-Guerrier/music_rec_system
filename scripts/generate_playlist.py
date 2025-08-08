"""End‑to‑end playlist generation and explanation.

This script ties together the fingerprint recogniser, sequencing engine
and LLM explanation to produce a mini playlist from a recorded audio
snippet.  It first identifies the current track using Dejavu, then
generates a sequence of follow‑up tracks according to a chosen policy
(smooth or contrast).  For each transition, it calls a local LLM via
Ollama to provide a short musical rationale.

Usage:

    python generate_playlist.py --input-audio path/to/snippet.wav \
        --length 10 --policy smooth

If you already know the starting track, you can bypass fingerprint
recognition by specifying ``--start-path /absolute/path/to/track.mp3``.
"""

import argparse
import os
from pathlib import Path
from typing import List, Optional

import yaml
from dejavu import Dejavu
from dejavu.recognize import FileRecognizer

from sequencer import Sequencer
from explanation import explain_transition
import sys


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def recognise_track(snippet_path: Path, config_path: str) -> Optional[str]:
    """Identify the song represented in ``snippet_path`` using Dejavu.

    Returns the full path of the recognised track (as stored in
    ``embedding_map``) or ``None`` if no match is found.  The match
    uses the ``song_name`` returned by Dejavu to search for a file
    whose basename matches.
    """
    cfg = load_config(config_path)
    djv_cfg = {
        "database": {
            "type": "sqlite",
            "connection": cfg.get("database_path"),
        }
    }
    djv = Dejavu(djv_cfg)
    recognizer = FileRecognizer(djv)
    result = recognizer.recognize_file(str(snippet_path))
    if result is None or not result.get('song_name'):
        return None
    song_name = result['song_name']
    # Remove extension if present
    base = os.path.splitext(song_name)[0].lower()
    # Load embedding mapping
    emb_map_path = Path(cfg.get("embedding_file")).with_suffix(".mapping.txt")
    with open(emb_map_path, "r", encoding="utf-8") as f:
        paths = [line.strip() for line in f if line.strip()]
    # Find a path whose stem matches the song name
    for p in paths:
        stem = Path(p).stem.lower()
        if stem == base:
            return p
    return None


def generate_playlist(start_path: str, length: int, policy: str, config_path: str) -> List[str]:
    seq = Sequencer(config_path)
    seq.load_data()
    playlist_indices = seq.generate_playlist(start_path, length=length, policy_name=policy)
    return [seq.embedding_map[idx] for idx in playlist_indices]


def main(argv: List[str]) -> None:
    parser = argparse.ArgumentParser(description="Generate a playlist from an audio snippet")
    parser.add_argument("--input-audio", type=Path, help="Path to recorded snippet (e.g. WAV/MP3)")
    parser.add_argument("--start-path", type=Path, help="Optional: absolute path to starting track to skip fingerprinting")
    parser.add_argument("--length", type=int, default=10, help="Number of tracks in the playlist")
    parser.add_argument("--policy", type=str, default="smooth", choices=["smooth", "contrast"],
                        help="Sequencing policy to use")
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "config.yaml",
                        help="Path to configuration YAML")
    args = parser.parse_args(argv)
    # Determine starting track path
    if args.start_path:
        start_path_str = os.path.abspath(args.start_path)
    else:
        if not args.input_audio:
            print("Error: either --start-path or --input-audio must be provided")
            return
        recognised = recognise_track(args.input_audio, str(args.config))
        if recognised is None:
            print("Could not recognise the input snippet.  Try fingerprinting your library first.")
            return
        start_path_str = recognised
        print(f"Recognised current track: {start_path_str}")
    # Generate playlist
    seq = Sequencer(str(args.config))
    seq.load_data()
    try:
        playlist_indices = seq.generate_playlist(start_path_str, length=args.length, policy_name=args.policy)
    except Exception as e:
        print(f"Error generating playlist: {e}")
        return
    # Print playlist with LLM explanations
    print(f"Generated playlist ({args.policy} policy):")
    tracks = [seq.embedding_map[idx] for idx in playlist_indices]
    prev = None
    for i, track_path in enumerate(tracks):
        meta = seq.features.get(track_path, {})
        title = meta.get('title') or Path(track_path).stem
        artist = meta.get('artist', '')
        if i == 0:
            print(f"{i+1:02d}. {title} – {artist}")
        else:
            # compute stats for explanation
            prev_meta = seq.features.get(prev)
            next_meta = meta
            stats = {
                'style': float(cosine_distance(seq.embeddings[playlist_indices[i-1]], seq.embeddings[playlist_indices[i]])),
                'mood': float(np.linalg.norm(seq._get_mood_vector(prev) - seq._get_mood_vector(track_path))),
                'bpm_i': prev_meta.get('tempo', 0.0),
                'bpm_j': next_meta.get('tempo', 0.0),
                'key_i': prev_meta.get('key', 0),
                'key_j': next_meta.get('key', 0),
                'energy': abs(prev_meta.get('energy', 0.0) - next_meta.get('energy', 0.0)),
            }
            try:
                expl = explain_transition(prev_meta, next_meta, stats, policy=args.policy, config_path=str(args.config))
            except Exception as e:
                expl = f"(Explanation unavailable: {e})"
            print(f"{i+1:02d}. {title} – {artist}\n    {expl}")
        prev = track_path


if __name__ == "__main__":
    # Lazy import of numpy and cosine_distance to avoid heavy deps during import
    import numpy as np  # type: ignore
    from sequencer import cosine_distance  # type: ignore
    main(sys.argv[1:])