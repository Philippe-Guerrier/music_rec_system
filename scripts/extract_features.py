# scripts/extract_features.py  (Windows-safe, no Essentia)
import argparse, json, os, sys
from pathlib import Path
import numpy as np
import soundfile as sf
import librosa
import yaml
from musicnn.extractor import extractor as musicnn_extractor
from rich.progress import track

# List of required packages
packages = [
    "soundfile",
    "mutagen",
    "librosa==0.10.2.post1",
    "numba==0.59.1",
    "llvmlite==0.42.0",
    "musicnn",
    "scikit-learn",
    "numpy",
    "scipy",
    "rich",
    "pyyaml"
]

# Install missing ones automatically
for pkg in packages:
    try:
        __import__(pkg.split("==")[0])
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", pkg])

def estimate_key(y, sr):
    # crude key estimate via chroma + template correlation
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    pitch_class_profile = chroma.mean(axis=1)
    # Major/minor templates (Krumhansl-ish)
    K_MAJOR = np.array([6.35,2.23,3.48,2.33,4.38,4.09,2.52,5.19,2.39,3.66,2.29,2.88])
    K_MINOR = np.array([6.33,2.68,3.52,5.38,2.60,3.53,2.54,4.75,3.98,2.69,3.34,3.17])
    # rotate templates to match best alignment
    majors = [np.roll(K_MAJOR, k) for k in range(12)]
    minors = [np.roll(K_MINOR, k) for k in range(12)]
    s_major = np.array([np.dot(pitch_class_profile, t) for t in majors])
    s_minor = np.array([np.dot(pitch_class_profile, t) for t in minors])
    if s_major.max() >= s_minor.max():
        return int(np.argmax(s_major)), "major"
    return int(np.argmax(s_minor)), "minor"

def energy_proxy(y):
    # RMS energy (0..1-ish after normalization)
    rms = librosa.feature.rms(y=y).mean()
    return float(rms)

def danceability_proxy(y, sr, tempo):
    # very simple: spectral flatness + tempo in a band → heuristic 0..1
    flat = librosa.feature.spectral_flatness(y=y).mean()
    tnorm = min(1.0, max(0.0, (tempo - 60) / 120.0))
    return float(0.5*tnorm + 0.5*(1.0 - flat))

def mood_proxies(y, sr):
    # proxy valence/arousal: centroid/rolloff-related heuristics
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr).mean()
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.85).mean()
    zcr = librosa.feature.zero_crossing_rate(y).mean()
    # normalize roughly
    arousal = float(np.tanh((centroid / 4000.0) + (zcr * 3)))
    valence = float(np.tanh((rolloff / 6000.0) - (zcr * 2)))
    return valence, arousal

def musicnn_tags(path):
    # returns top tags with scores using pretrained MSD_musicnn
    try:
        _, tags, _ = musicnn_extractor(path, model='MSD_musicnn', extract_features=False)
        # tags is list of (tag, score)
        tags = sorted(tags, key=lambda x: x[1], reverse=True)[:8]
        return {t:s for t,s in tags}
    except Exception:
        return {}

def process_file(path):
    # mono mixdown; librosa handles resampling internally
    y, sr = librosa.load(path, sr=22050, mono=True)
    # tempo
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    # key
    key_pc, mode = estimate_key(y, sr)
    # energy & mood proxies
    energy = energy_proxy(y)
    valence, arousal = mood_proxies(y, sr)
    # tags (slowish; cache later if needed)
    tags = musicnn_tags(str(path))
    return {
        "path": str(path),
        "tempo": float(tempo),
        "key_pc": int(key_pc),     # 0=C, 1=C#, ...
        "mode": mode,              # "major" or "minor"
        "energy": energy,
        "valence": valence,
        "arousal": arousal,
        "tags": tags
    }

def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--music-dir", required=True)
    p.add_argument("--out", default=None, help="Override output file path in config.yaml")
    p.add_argument("--ext", nargs="+", default=[".mp3",".flac",".wav",".m4a",".ogg"])
    args = p.parse_args(argv)

    with open("config.yaml","r",encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    out_file = args.out or cfg.get("feature_file","data/features.json")

    root = Path(args.music_dir)
    files = [p for p in root.rglob("*") if p.suffix.lower() in set(args.ext)]
    os.makedirs(Path(out_file).parent, exist_ok=True)

    results = []
    for fpath in track(files, description="Extracting features (Librosa + MusicNN)"):
        try:
            results.append(process_file(fpath))
        except Exception as e:
            print(f"[WARN] failed on {fpath}: {e}")

    with open(out_file,"w",encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"Wrote {len(results)} tracks → {out_file}")

if __name__ == "__main__":
    main()
