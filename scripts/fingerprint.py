"""Fingerprint your music library using Dejavu.

This script scans a directory for audio files, computes a compact fingerprint
for each track, and stores the result in a local SQLite database.  The
fingerprint database can later be queried to identify unknown audio snippets.

Usage:
    python fingerprint.py --music-dir /path/to/music --extensions .mp3 .flac .wav

The database path is read from ``config.yaml`` (``database_path``).  If the
database does not exist it will be created automatically.
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Iterable

import yaml
from dejavu import Dejavu
from dejavu.recognize import FileRecognizer


def load_config(config_path: str) -> dict:
    """Load the YAML configuration file and return a dict for Dejavu.

    The configuration contains a ``database_path`` entry pointing to the
    SQLite database.  This function wraps it into the structure expected by
    Dejavu's API.
    """
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    db_path = cfg.get("database_path")
    if not db_path:
        raise ValueError("config.yaml must define 'database_path'")
    return {
        "database": {
            "type": "sqlite",
            "connection": db_path,
        }
    }


def fingerprint_directory(music_dir: Path, extensions: Iterable[str], djv_config: dict) -> None:
    """Fingerprint all files under ``music_dir`` with the given extensions.

    :param music_dir: Path to the directory containing audio files.
    :param extensions: Iterable of file extensions (e.g. [".mp3", ".flac"]).
    :param djv_config: Dejavu configuration dict.
    """
    djv = Dejavu(djv_config)
    print(f"Fingerprinting directory: {music_dir}")
    # Dejavu expects a list of extensions without the dot
    exts = [ext.lstrip(".") for ext in extensions]
    djv.fingerprint_directory(str(music_dir), exts)
    print("Fingerprinting complete.")


def recognise_snippet(snippet_path: Path, djv_config: dict) -> None:
    """Recognise a single audio snippet and print the result.

    :param snippet_path: Path to the WAV/MP3/FLAC file to recognise.
    :param djv_config: Dejavu configuration dict.
    """
    djv = Dejavu(djv_config)
    recognizer = FileRecognizer(djv)
    result = recognizer.recognize_file(str(snippet_path))
    if result is None:
        print("No match found.")
    else:
        print(f"Recognised: {result.get('song_name')} (confidence {result.get('confidence'):.2f})")


def parse_args(argv: Iterable[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fingerprint music library or recognise a snippet.")
    parser.add_argument("--music-dir", type=Path, help="Directory of music files to fingerprint")
    parser.add_argument("--extensions", nargs="*", default=[".mp3", ".flac", ".wav"],
                        help="File extensions to fingerprint (e.g. .mp3 .flac .wav)")
    parser.add_argument("--snippet", type=Path, help="Optional: recognise this audio file instead of fingerprinting")
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "config.yaml",
                        help="Path to configuration YAML")
    return parser.parse_args(argv)


def main(argv: Iterable[str]) -> None:
    args = parse_args(argv)
    # Load configuration for Dejavu
    djv_config = load_config(str(args.config))
    if args.snippet:
        recognise_snippet(args.snippet, djv_config)
    else:
        if not args.music_dir:
            print("Error: --music-dir is required when not recognising a snippet.", file=sys.stderr)
            sys.exit(1)
        fingerprint_directory(args.music_dir, args.extensions, djv_config)


if __name__ == "__main__":
    main(sys.argv[1:])