"""Environment-driven runtime configuration; no embedded credentials."""
import os
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    api_key: str = field(repr=False)
    data_dir: Path
    base_url: str = "https://integrate.api.nvidia.com/v1"
    chat_model: str = "nvidia/nemotron-3.5-super-vl-120b-a12b"
    embedding_model: str = "nvidia/nemotron-3.5-embed-8b"
    chunk_size: int = 600
    chunk_overlap: int = 150
    top_k: int = 3
    temperature: float = 1.0
    max_completion_tokens: int = 4096
    max_retries: int = 2
    max_rewrites: int = 2

    @classmethod
    def from_env(cls, project_root: Path | None = None) -> "Settings":
        root = project_root or Path(__file__).resolve().parents[2]
        load_dotenv(root / ".env", override=False)
        key = os.getenv("NVIDIA_API_KEY", "").strip()
        if not key or key == "your_nvidia_api_key_here":
            raise ValueError("Set NVIDIA_API_KEY in .env or your environment.")
        path = Path(os.getenv("DATA_DIR", "data")).expanduser()
        if not path.is_absolute():
            path = root / path
        settings = cls(
            api_key=key, data_dir=path,
            base_url=os.getenv("NVIDIA_BASE_URL", cls.base_url),
            chat_model=os.getenv("NVIDIA_CHAT_MODEL", cls.chat_model),
            embedding_model=os.getenv("NVIDIA_EMBEDDING_MODEL", cls.embedding_model),
            chunk_size=int(os.getenv("CHUNK_SIZE", "600")),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "150")),
            top_k=int(os.getenv("TOP_K", "3")),
            temperature=float(os.getenv("TEMPERATURE", "1")),
            max_completion_tokens=int(os.getenv("MAX_COMPLETION_TOKENS", "4096")),
            max_retries=int(os.getenv("MAX_RETRIES", "2")),
            max_rewrites=int(os.getenv("MAX_REWRITES", "2")),
        )
        if not 0 <= settings.chunk_overlap < settings.chunk_size:
            raise ValueError("Require 0 <= CHUNK_OVERLAP < CHUNK_SIZE.")
        if min(settings.top_k, settings.max_completion_tokens) <= 0:
            raise ValueError("TOP_K and MAX_COMPLETION_TOKENS must be positive.")
        if min(settings.max_retries, settings.max_rewrites) < 0:
            raise ValueError("Retry limits must be non-negative.")
        return settings
