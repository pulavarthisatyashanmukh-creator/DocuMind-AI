"""Download the ONNX version of all-MiniLM-L6-v2 into the project folder.

Provenance:
    Repository : https://huggingface.co/Xenova/all-MiniLM-L6-v2
    Revision   : pinned commit (see ONNX_REPO_REVISION)
    License    : Apache-2.0
    Source     : ONNX conversion of sentence-transformers/all-MiniLM-L6-v2

Every file is checked against a SHA-256 checksum after download.

Usage from the project root:

    .venv/Scripts/python.exe -m scripts.fetch_onnx_model

The files are saved in models/all-MiniLM-L6-v2-onnx/. The download happens
once. Later runs use the local files and do not need the network.
"""

from documind.embeddings.onnx_embedder import (
    ONNX_FILE_SHA256,
    ONNX_FILES,
    ONNX_LICENSE,
    ONNX_MODEL_DIR,
    ONNX_REPO_ID,
    ONNX_REPO_REVISION,
    ONNX_REPO_URL,
    ensure_onnx_model_files,
    missing_onnx_files,
    sha256_of_file,
)


def main() -> None:
    print(f"Repository : {ONNX_REPO_ID}")
    print(f"URL        : {ONNX_REPO_URL}")
    print(f"Revision   : {ONNX_REPO_REVISION}")
    print(f"License    : {ONNX_LICENSE}")
    print(f"Target     : {ONNX_MODEL_DIR}")
    missing = missing_onnx_files(ONNX_MODEL_DIR)
    if not missing:
        print("All model files are already present. Checking checksums...")
    else:
        print("Downloading:", ", ".join(missing))
    ensure_onnx_model_files(ONNX_MODEL_DIR, ONNX_FILES, ONNX_REPO_ID, ONNX_REPO_REVISION)
    for name in ONNX_FILES:
        path = ONNX_MODEL_DIR / name
        digest = sha256_of_file(path)
        expected = ONNX_FILE_SHA256.get(name, "")
        state = "OK" if digest == expected else "MISMATCH"
        print(f"  {name}: {path.stat().st_size:,} bytes, sha256 {digest[:16]}... [{state}]")


if __name__ == "__main__":
    main()
