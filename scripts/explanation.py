"""Generate natural‑language explanations for track transitions using a local LLM.

This module defines a helper function that constructs a concise prompt for
a large language model (e.g. Qwen 2.5 VL 3B) and invokes it via the
[Ollama](https://ollama.ai/) CLI.  The prompt includes the current
track, the next candidate track, and high‑level statistics (style
distance, mood delta, BPM/key differences, etc.).  The LLM is asked
to produce a short explanation (≤6 sentences) for why the transition
is appropriate under the chosen policy.

Example usage:

    from explanation import explain_transition
    expl = explain_transition(curr_meta, next_meta, stats, policy='smooth', config=config)
    print(expl)

Note: This function requires the `ollama` binary to be installed and the
desired model to be available locally.  If no model is found or
``ollama`` is not in your PATH, the function will raise an error.
"""

import json
import subprocess
from typing import Dict, Any

import yaml


def load_config(config_path: str) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_prompt(curr: Dict[str, Any], nxt: Dict[str, Any], stats: Dict[str, float], policy: str) -> str:
    """Construct a system and user prompt for the LLM.

    The prompt tells the model to be concise and uses the given statistics
    to justify the transition.  It ends with a special stop token ``</END>``
    so that Ollama stops generation when reached.
    """
    system_msg = (
        "You are a concise music adviser (max 6 sentences)."
    )
    user_msg = (
        f"Current track: {curr.get('title', curr['track'])} – {curr.get('artist', '')}\n"
        f"Next candidate: {nxt.get('title', nxt['track'])} – {nxt.get('artist', '')}\n"
        f"Stats: style_distance={stats['style']:.2f}, mood_delta={stats['mood']:.2f}, "
        f"bpm: {stats['bpm_i']}→{stats['bpm_j']}, key: {stats['key_i']}→{stats['key_j']}, "
        f"energy_delta={stats['energy']:.2f}\n"
        f"Explain why this is a good {policy} transition for focus. End with 1 emoji." 
        f"</END>"
    )
    # Format as chat prompt expected by Ollama
    prompt = json.dumps([
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ])
    return prompt


def explain_transition(curr: Dict[str, Any], nxt: Dict[str, Any], stats: Dict[str, float],
                       policy: str, config_path: str = "config.yaml") -> str:
    """Call the local LLM via Ollama to generate a transition explanation.

    :param curr: Metadata of the current track (must include 'track', 'tempo', 'key', 'energy', 'valence', 'arousal')
    :param nxt: Metadata of the next track (same fields as curr)
    :param stats: Precomputed distances (style, mood, bpm, key, energy)
    :param policy: Name of the policy ('smooth' or 'contrast') to include in the prompt
    :param config_path: Path to config.yaml for model and options settings
    :return: Generated explanation as a string
    """
    cfg = load_config(config_path)
    model = cfg.get("ollama_model", "qwen2.5vl:3b")
    options = cfg.get("ollama_options", {})
    # Build prompt
    prompt = build_prompt(curr, nxt, stats, policy)
    # Construct CLI command
    cmd = [
        "ollama", "run", model,
        "--json",  # instruct Ollama to accept JSON chat format
        "--options", json.dumps(options),
    ]
    try:
        result = subprocess.run(cmd, input=prompt.encode('utf-8'), capture_output=True, check=True)
    except FileNotFoundError:
        raise RuntimeError(
            "The 'ollama' executable was not found.  Please install Ollama and ensure it is in your PATH."
        )
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"Ollama returned an error: {e.stderr.decode('utf-8')}")
    # Ollama outputs JSON per line (stream).  Take the last line as the message.
    lines = result.stdout.decode('utf-8').splitlines()
    if not lines:
        return ""
    last = json.loads(lines[-1])
    content = last.get('message', {}).get('content', '')
    return content.strip()