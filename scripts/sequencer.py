"""Playlist sequencing based on audio features and embeddings.

This module provides functions to choose the next track given a current
track and a pool of candidates.  The cost function combines style
distance (1 – cosine similarity of CLAP embeddings), mood difference
(L2 distance of valence/arousal), tempo difference, key distance
(circle of fifths), and energy difference.  Different weighting
schemes and contrast policies can be defined in ``config.yaml``.

Example usage:

    from sequencer import load_data, Sequencer
    seq = Sequencer(config_path="config.yaml")
    seq.load_data()
    playlist = seq.generate_playlist(start_track_id, length=20, policy='smooth')
    for track, explanation in playlist:
        print(track['title'], explanation)
"""

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import yaml


def circle_of_fifths_distance(k1: int, k2: int) -> int:
    """Compute the distance between two keys on the circle of fifths.

    Keys are encoded as integers 0–11 (C=0, G=7, etc.).  The distance
    is the minimum number of fifths between them (mod 12).
    """
    # Represent each key as a position on the circle of fifths: C->0, G->1, D->2, A->3, E->4, B->5, F#/Gb->6, C#/Db->7, G#/Ab->8, D#/Eb->9, A#/Bb->10, F->11
    circle = [0, 7, 2, 9, 4, 11, 6, 1, 8, 3, 10, 5]
    pos = {k: i for i, k in enumerate(circle)}
    i1 = pos.get(k1 % 12, 0)
    i2 = pos.get(k2 % 12, 0)
    diff = abs(i1 - i2)
    return min(diff, 12 - diff)


def cosine_distance(u: np.ndarray, v: np.ndarray) -> float:
    """Return 1 - cosine similarity between two vectors."""
    # Add small epsilon to avoid division by zero
    eps = 1e-8
    dot = float(np.dot(u, v))
    norm = (np.linalg.norm(u) * np.linalg.norm(v)) + eps
    return 1.0 - dot / norm


class Sequencer:
    def __init__(self, config_path: str = "config.yaml") -> None:
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)
        self.embeddings: np.ndarray = np.empty((0, 512), dtype=np.float32)
        self.embedding_map: List[str] = []
        self.features: Dict[str, Dict] = {}

    def load_data(self) -> None:
        """Load embeddings, feature metadata and mapping from disk."""
        emb_path = Path(self.config.get("embedding_file"))
        map_path = emb_path.with_suffix(".mapping.txt")
        feat_path = Path(self.config.get("feature_file"))
        # Load embeddings
        self.embeddings = np.load(emb_path)
        # Load mapping
        with open(map_path, "r", encoding="utf-8") as f:
            self.embedding_map = [line.strip() for line in f if line.strip()]
        if self.embeddings.shape[0] != len(self.embedding_map):
            raise ValueError("Mismatch between number of embeddings and mapping entries")
        # Normalize embeddings for cosine similarity
        self.embeddings = self.embeddings / (np.linalg.norm(self.embeddings, axis=1, keepdims=True) + 1e-8)
        # Load feature metadata
        with open(feat_path, "r", encoding="utf-8") as f:
            feats = json.load(f)
        # Build dict keyed by file path
        self.features = {entry["track"]: entry for entry in feats}
        print(f"Loaded {len(self.embeddings)} embeddings and {len(self.features)} feature entries")

    def _get_style_vector(self, track_index: int) -> np.ndarray:
        """Return the normalised CLAP embedding for the track at ``track_index``."""
        return self.embeddings[track_index]

    def _get_mood_vector(self, track_path: str) -> np.ndarray:
        f = self.features.get(track_path)
        return np.array([f.get("valence", 0.0), f.get("arousal", 0.0)], dtype=np.float32)

    def _get_scalar(self, track_path: str, key: str) -> float:
        return float(self.features.get(track_path).get(key, 0.0))

    def cost(self, i: int, j: int, w: Dict[str, float]) -> float:
        """Compute transition cost from track ``i`` to track ``j`` using weights ``w``."""
        path_i = self.embedding_map[i]
        path_j = self.embedding_map[j]
        # Style distance (1 - cosine similarity)
        c_style = w['style'] * cosine_distance(self._get_style_vector(i), self._get_style_vector(j))
        # Mood difference (L2)
        mood_i = self._get_mood_vector(path_i)
        mood_j = self._get_mood_vector(path_j)
        c_mood = w['mood'] * float(np.linalg.norm(mood_i - mood_j))
        # Tempo difference with cap
        bpm_i = self._get_scalar(path_i, "tempo")
        bpm_j = self._get_scalar(path_j, "tempo")
        c_tempo = w['tempo'] * min(abs(bpm_i - bpm_j), w.get('tempo_cap', 10))
        # Key distance on circle of fifths
        key_i = int(self._get_scalar(path_i, "key"))
        key_j = int(self._get_scalar(path_j, "key"))
        c_key = w['key'] * circle_of_fifths_distance(key_i, key_j)
        # Energy difference
        energy_i = self._get_scalar(path_i, "energy")
        energy_j = self._get_scalar(path_j, "energy")
        c_energy = w['energy'] * abs(energy_i - energy_j)
        return c_style + c_mood + c_tempo + c_key + c_energy

    def next_track(self, current: int, candidates: List[int], step: int, policy_name: str) -> int:
        """Select the next track index based on the given policy.

        :param current: index of the current track in the embeddings array
        :param candidates: list of candidate indices to consider
        :param step: 0-based index of the current position in the playlist
        :param policy_name: 'smooth' or 'contrast'
        :return: index of the chosen next track
        """
        # Load policy parameters
        if policy_name == 'smooth':
            policy = self.config['smooth_policy']
        elif policy_name == 'contrast':
            policy = self.config['contrast_policy']
        else:
            raise ValueError(f"Unknown policy: {policy_name}")
        # Base weights
        weights = policy['smooth_w'].copy()
        # Determine if this is a contrast slot
        is_contrast = policy.get('contrast_every', 0) > 0 and (step % policy['contrast_every'] == 0) and step > 0
        candidate_subset = candidates
        if is_contrast:
            # Invert style weight to reward dissimilarity
            weights['style'] = -abs(policy['contrast_w'])
            # Filter candidates by mood/tempo/key thresholds
            mood_thr = policy['mood_thr']
            bpm_thr = policy['bpm_thr']
            key_thr = policy['key_thr']
            path_curr = self.embedding_map[current]
            mood_curr = self._get_mood_vector(path_curr)
            bpm_curr = self._get_scalar(path_curr, "tempo")
            key_curr = int(self._get_scalar(path_curr, "key"))
            candidate_subset = []
            for idx in candidates:
                path_c = self.embedding_map[idx]
                # Mood difference
                mood_c = self._get_mood_vector(path_c)
                if np.linalg.norm(mood_curr - mood_c) > mood_thr:
                    continue
                # Tempo difference
                bpm_c = self._get_scalar(path_c, "tempo")
                if abs(bpm_curr - bpm_c) > bpm_thr:
                    continue
                # Key distance
                key_c = int(self._get_scalar(path_c, "key"))
                if circle_of_fifths_distance(key_curr, key_c) > key_thr:
                    continue
                candidate_subset.append(idx)
            if not candidate_subset:
                candidate_subset = candidates
        # Choose candidate with minimal cost
        best = min(candidate_subset, key=lambda idx: self.cost(current, idx, weights))
        return best

    def generate_playlist(self, start_track_path: str, length: int = 10, policy_name: str = 'smooth') -> List[int]:
        """Generate a playlist of given length starting from ``start_track_path``.

        Returns a list of embedding indices corresponding to the chosen tracks.
        """
        # Map start path to index
        try:
            current = self.embedding_map.index(start_track_path)
        except ValueError:
            raise ValueError(f"Start track {start_track_path} not found in embedding map")
        playlist_indices = [current]
        candidates = list(range(len(self.embedding_map)))
        # Remove current track from candidate set
        candidates.remove(current)
        for step in range(1, length):
            next_idx = self.next_track(playlist_indices[-1], candidates, step, policy_name)
            playlist_indices.append(next_idx)
            candidates.remove(next_idx)
            if not candidates:
                break
        return playlist_indices