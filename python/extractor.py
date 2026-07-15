import json
import numpy as np
import ollama
from pathlib import Path
from datetime import datetime


def dump_embeddings(prompt: str, model: str, out_dir: str):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[tokenscope] Requesting embeddings from model '{model}'...")
    resp = ollama.embeddings(model=model, prompt=prompt)

    # ------------------------------------------------------------
    # 1. Validate response structure
    # ------------------------------------------------------------
    if "layers" not in resp:
        raise ValueError(
            "Model did not return per-layer embeddings. "
            "Your model may not support this feature."
        )

    if "tokens" not in resp:
        raise ValueError("Model did not return token list.")

    layers = np.array(resp["layers"], dtype=np.float32)

    if layers.ndim != 3:
        raise ValueError(
            f"Expected layers to be 3D (layers × tokens × dim), got shape {layers.shape}"
        )

    num_layers, num_tokens, hidden_dim = layers.shape
    print(
        f"[tokenscope] Received embeddings: "
        f"{num_layers} layers, {num_tokens} tokens, dim={hidden_dim}"
    )

    # ------------------------------------------------------------
    # 2. Save NPZ embeddings
    # ------------------------------------------------------------
    npz_path = out_dir / "embeddings.npz"
    np.savez(npz_path, layers=layers)
    print(f"[tokenscope] Saved embeddings → {npz_path}")

    # ------------------------------------------------------------
    # 3. Save tokens JSON
    # ------------------------------------------------------------
    tokens = [{"text": t, "id": i, "position": i} for i, t in enumerate(resp["tokens"])]

    tokens_path = out_dir / "tokens.json"
    with tokens_path.open("w", encoding="utf-8") as f:
        json.dump(tokens, f, ensure_ascii=False, indent=2)

    print(f"[tokenscope] Saved tokens → {tokens_path}")

    # ------------------------------------------------------------
    # 4. Save metadata (optional but very useful)
    # ------------------------------------------------------------
    metadata = {
        "model": model,
        "prompt": prompt,
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "num_layers": num_layers,
        "num_tokens": num_tokens,
        "hidden_dim": hidden_dim,
    }

    meta_path = out_dir / "metadata.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"[tokenscope] Saved metadata → {meta_path}")
    print("[tokenscope] Done.")


if __name__ == "__main__":
    dump_embeddings(
        prompt="Explain quantum entanglement.",
        model="qwen2.5:7b",
        out_dir="examples/qwen2.5",
    )
