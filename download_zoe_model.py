from pathlib import Path

from huggingface_hub import hf_hub_download


MODEL_REPO = "Tdog123/zoe-v2"
MODEL_FILE = "best_model_v56_frontier_4096.pt"
MODEL_DIR = Path(__file__).resolve().parent / "models"


def main() -> None:
    MODEL_DIR.mkdir(exist_ok=True)
    target = MODEL_DIR / MODEL_FILE
    if target.exists():
        print(f"[OK] Zoe model already exists: {target}")
        return

    print(f"[INFO] Downloading {MODEL_FILE} from public Hugging Face repository...")
    downloaded = hf_hub_download(
        repo_id=MODEL_REPO,
        filename=MODEL_FILE,
        repo_type="model",
        local_dir=MODEL_DIR,
    )
    print(f"[OK] Zoe model downloaded to: {downloaded}")


if __name__ == "__main__":
    main()
