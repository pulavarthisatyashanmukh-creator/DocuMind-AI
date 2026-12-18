"""ONNX Runtime embedder for all-MiniLM-L6-v2 (CPU only).

This backend does not need PyTorch. It uses:
    - onnxruntime for inference (CPU execution provider)
    - tokenizers for WordPiece tokenization
    - a pretrained ONNX export of all-MiniLM-L6-v2 from Hugging Face
      (repository Xenova/all-MiniLM-L6-v2, the ONNX conversion of
      sentence-transformers/all-MiniLM-L6-v2)

Pooling follows the model card: mean pooling over the token vectors,
weighted by the attention mask. The result is L2-normalized, so dot
product equals cosine similarity. Output dimension is 384.
"""

import hashlib
import logging
from pathlib import Path

import numpy as np

from documind.config import PROJECT_ROOT
from documind.embeddings.sentence_embedder import (
    DEFAULT_MODEL_NAME,
    BaseSentenceEmbedder,
)

logger = logging.getLogger(__name__)

# Model provenance:
#   Repository : https://huggingface.co/Xenova/all-MiniLM-L6-v2
#   Revision   : 751bff37182d3f1213fa05d7196b954e230abad9 (pinned commit)
#   License    : Apache-2.0
#   Source     : ONNX conversion of sentence-transformers/all-MiniLM-L6-v2
# The SHA-256 checksums below come from the pinned Hugging Face revision.
ONNX_REPO_ID = "Xenova/all-MiniLM-L6-v2"
ONNX_REPO_REVISION = "751bff37182d3f1213fa05d7196b954e230abad9"
ONNX_REPO_URL = "https://huggingface.co/Xenova/all-MiniLM-L6-v2"
ONNX_LICENSE = "apache-2.0"
ONNX_MODEL_DIR = PROJECT_ROOT / "models" / "all-MiniLM-L6-v2-onnx"
ONNX_MODEL_FILE = "onnx/model.onnx"
ONNX_TOKENIZER_FILE = "tokenizer.json"
# Files needed for inference. tokenizer.json holds the full tokenizer.
ONNX_FILES = (ONNX_MODEL_FILE, ONNX_TOKENIZER_FILE, "config.json")
ONNX_FILE_SHA256 = {
    "onnx/model.onnx": "759c3cd2b7fe7e93933ad23c4c9181b7396442a2ed746ec7c1d46192c469c46e",
    "tokenizer.json": "da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0",
    "config.json": "7135149f7cffa1a573466c6e4d8423ed73b62fd2332c575bf738a0d033f70df7",
}
ONNX_DIMENSION = 384
ONNX_MAX_TOKENS = 256  # all-MiniLM-L6-v2 uses max_seq_length = 256
ONNX_BACKEND_NAME = "onnxruntime/all-MiniLM-L6-v2"


def missing_onnx_files(model_dir: Path = ONNX_MODEL_DIR) -> list[str]:
    """Return the list of model files that are not present in model_dir."""
    return [name for name in ONNX_FILES if not (Path(model_dir) / name).is_file()]


def sha256_of_file(path: Path) -> str:
    """Return the SHA-256 checksum of one file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_onnx_model_files(model_dir: Path = ONNX_MODEL_DIR) -> None:
    """Check that model files exist and match the pinned checksums.

    Raises FileNotFoundError when a file is missing and ValueError when a
    checksum differs (a damaged or unexpected file).
    """
    model_dir = Path(model_dir)
    missing = missing_onnx_files(model_dir)
    if missing:
        raise FileNotFoundError(
            f"ONNX model files are missing in {model_dir}: {', '.join(missing)}. "
            "Run: python -m scripts.fetch_onnx_model"
        )
    for name in ONNX_FILES:
        expected = ONNX_FILE_SHA256.get(name)
        if expected is None:
            continue
        actual = sha256_of_file(model_dir / name)
        if actual != expected:
            raise ValueError(
                f"Checksum mismatch for {name}: expected {expected}, got {actual}. "
                "Delete the file and run python -m scripts.fetch_onnx_model again."
            )


def ensure_onnx_model_files(
    model_dir: Path = ONNX_MODEL_DIR,
    files: tuple[str, ...] = ONNX_FILES,
    repo_id: str = ONNX_REPO_ID,
    revision: str = ONNX_REPO_REVISION,
) -> Path:
    """Download missing model files from Hugging Face into model_dir.

    Uses huggingface_hub with a pinned repository revision. The downloads
    are checked against the expected SHA-256 checksums. Existing files are
    kept and verified, so the download happens only once.
    """
    model_dir = Path(model_dir)
    missing = [name for name in files if not (model_dir / name).is_file()]
    if missing:
        try:
            from huggingface_hub import hf_hub_download
        except Exception as exc:  # ImportError or a blocked DLL
            raise RuntimeError(
                f"Cannot download the ONNX model because huggingface_hub "
                f"is not available: {exc}"
            ) from exc

        model_dir.mkdir(parents=True, exist_ok=True)
        for name in missing:
            logger.info("Downloading %s from %s @ %s", name, repo_id, revision)
            downloaded = hf_hub_download(
                repo_id=repo_id,
                filename=name,
                revision=revision,
                local_dir=str(model_dir),
            )
            target = model_dir / name
            if Path(downloaded) != target and not target.is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(Path(downloaded).read_bytes())

    # Verify every file that is part of this model, even if it was kept.
    for name in files:
        expected = ONNX_FILE_SHA256.get(name)
        path = model_dir / name
        if expected is not None and path.is_file():
            actual = sha256_of_file(path)
            if actual != expected:
                raise ValueError(
                    f"Checksum mismatch for {name}: expected {expected}, got {actual}."
                )
    return model_dir


class OnnxSentenceEmbedder(BaseSentenceEmbedder):
    """Neural sentence embeddings from ONNX Runtime (CPU)."""

    def __init__(
        self,
        model_dir: str | Path | None = None,
        model_name: str = DEFAULT_MODEL_NAME,
        max_length: int = ONNX_MAX_TOKENS,
        batch_size: int = 32,
        allow_download: bool = False,
        verify_checksums: bool = True,
    ):
        # Import here so that missing packages fall back cleanly.
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self._model_dir = Path(ONNX_MODEL_DIR if model_dir is None else model_dir)
        self.model_name = model_name
        self.max_length = int(max_length)
        self.batch_size = int(batch_size)

        if missing_onnx_files(self._model_dir):
            if not allow_download:
                raise FileNotFoundError(
                    "ONNX model files are missing in "
                    f"{self._model_dir}. Run: python -m scripts.fetch_onnx_model"
                )
            ensure_onnx_model_files(self._model_dir)
        elif verify_checksums:
            # Run the same checksum check for files that came from elsewhere.
            for name in ONNX_FILES:
                expected = ONNX_FILE_SHA256.get(name)
                path = self._model_dir / name
                if expected is not None and path.is_file():
                    actual = sha256_of_file(path)
                    if actual != expected:
                        raise ValueError(
                            f"Checksum mismatch for {name}: expected {expected}, "
                            f"got {actual}. Delete the file and run "
                            "python -m scripts.fetch_onnx_model again."
                        )

        tokenizer = Tokenizer.from_file(str(self._model_dir / ONNX_TOKENIZER_FILE))
        # Pad to the longest sequence in the batch; pad id 0, pad token [PAD].
        pad_id = tokenizer.token_to_id("[PAD]")
        pad_token = "[PAD]" if pad_id is None else tokenizer.id_to_token(pad_id)
        tokenizer.enable_truncation(max_length=self.max_length)
        tokenizer.enable_padding(pad_id=0 if pad_id is None else pad_id, pad_token=pad_token)
        self._tokenizer = tokenizer

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(self._model_dir / ONNX_MODEL_FILE),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self._input_names = {inp.name for inp in self._session.get_inputs()}

        self.name = ONNX_BACKEND_NAME
        self.is_neural = True
        self.is_fallback = False
        self.backend = "onnx"
        self.dimension = ONNX_DIMENSION
        # Check the real output dimension once at startup.
        probe = self._run_model(["probe"])
        if probe.shape[1] != self.dimension:
            self.dimension = int(probe.shape[1])

    def _run_model(self, texts: list[str]) -> np.ndarray:
        """Run the ONNX model on a batch and return L2-normalized vectors."""
        encodings = self._tokenizer.encode_batch(list(texts))
        input_ids = np.asarray([enc.ids for enc in encodings], dtype=np.int64)
        attention_mask = np.asarray(
            [enc.attention_mask for enc in encodings], dtype=np.int64
        )
        feeds: dict[str, np.ndarray] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if "token_type_ids" in self._input_names:
            feeds["token_type_ids"] = np.asarray(
                [enc.type_ids for enc in encodings], dtype=np.int64
            )

        outputs = self._session.run(None, feeds)
        token_vectors = np.asarray(outputs[0], dtype=np.float32)
        # Some exports return (batch, hidden); others return last_hidden_state.
        if token_vectors.ndim == 3:
            # Attention-mask-aware mean pooling over the token axis.
            mask = attention_mask.astype(np.float32)[..., None]
            summed = np.sum(token_vectors * mask, axis=1)
            counts = np.clip(mask.sum(axis=1), 1e-9, None)
            sentence_vectors = summed / counts
        else:
            sentence_vectors = token_vectors

        norms = np.linalg.norm(sentence_vectors, axis=1, keepdims=True)
        safe_norms = np.where(norms == 0.0, 1.0, norms)
        normalized = sentence_vectors / safe_norms
        return normalized.astype(np.float32)

    def embed(self, texts: list[str]) -> np.ndarray:
        texts = list(texts)
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        rows: list[np.ndarray] = []
        # Empty text gives a zero vector (same rule as the lexical backend).
        non_empty_indices = [i for i, text in enumerate(texts) if text and text.strip()]
        result = np.zeros((len(texts), self.dimension), dtype=np.float32)
        if not non_empty_indices:
            return result
        non_empty_texts = [texts[i] for i in non_empty_indices]
        for start in range(0, len(non_empty_texts), self.batch_size):
            batch = non_empty_texts[start : start + self.batch_size]
            rows.extend(list(self._run_model(batch)))
        for row_index, values in zip(non_empty_indices, rows):
            result[row_index] = values
        return result
