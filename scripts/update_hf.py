"""
update_hf.py - one-shot update of the Hugging Face model repo.

Files needed (project layout):
    scripts/update_hf.py, scripts/hf_model_card.md
    docs/confusion_matrix.png
    models/config.json   (the extracted model folder)

Run from the project root with a Hugging Face token that has Write access:
    $env:HF_TOKEN="hf_..."
    python scripts/update_hf.py
    python scripts/update_hf.py --remove-pickles   (also deletes label_encoder.pkl and
                                                    training_args.bin from the model repo)
Safe to run more than once.
"""

import json
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi

TOKEN = os.getenv("HF_TOKEN")
if not TOKEN:
    sys.exit('HF_TOKEN is not set. Run: $env:HF_TOKEN="hf_..."')

HERE       = Path(__file__).parent
ROOT       = HERE.parent
MODELS_DIR = ROOT / "models"
MODEL_REPO = "prsubedi/solar-nlp-classifier"

# Same order as the LabelEncoder used in training (alphabetical)
LABELS = ["Earth Planetary", "Geophysics", "Solar Stellar", "Space Physics"]

needed = [MODELS_DIR / "config.json", HERE / "hf_model_card.md"]
missing = [str(p) for p in needed if not p.exists()]
if missing:
    sys.exit("Missing files:\n  " + "\n  ".join(missing))

api = HfApi(token=TOKEN)

# 1. Readable label names in config.json
cfg_path = MODELS_DIR / "config.json"
cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
cfg["id2label"] = {str(i): name for i, name in enumerate(LABELS)}
cfg["label2id"] = {name: i for i, name in enumerate(LABELS)}
cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
api.upload_file(
    path_or_fileobj=str(cfg_path),
    path_in_repo="config.json",
    repo_id=MODEL_REPO,
    repo_type="model",
    commit_message="Add id2label and label2id",
)
print("Uploaded config.json")

# Optional: drop pickle files from the model repo (labels now live in config.json)
if "--remove-pickles" in sys.argv:
    for name in ("label_encoder.pkl", "training_args.bin"):
        try:
            api.delete_file(
                path_in_repo=name,
                repo_id=MODEL_REPO,
                repo_type="model",
                commit_message=f"Remove {name} (labels are in config.json)",
            )
            print(f"Removed {name}")
        except Exception as e:
            print(f"Could not remove {name}: {e}")

# 2. Model card
api.upload_file(
    path_or_fileobj=str(HERE / "hf_model_card.md"),
    path_in_repo="README.md",
    repo_id=MODEL_REPO,
    repo_type="model",
    commit_message="Add model card",
)
print("Uploaded model card")

# 3. Confusion matrix referenced by the model card
cm_path = ROOT / "docs" / "confusion_matrix.png"
if cm_path.exists():
    api.upload_file(
        path_or_fileobj=str(cm_path),
        path_in_repo="confusion_matrix.png",
        repo_id=MODEL_REPO,
        repo_type="model",
        commit_message="Add confusion matrix",
    )
    print("Uploaded confusion_matrix.png")
else:
    print(f"WARNING: {cm_path} not found; the model card image will be broken")

print("\nDone.")
print(f"Model: https://huggingface.co/{MODEL_REPO}")
