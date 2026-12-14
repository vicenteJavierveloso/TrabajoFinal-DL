from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    """configuracion centralizada del sistema RAG"""

    model_config = SettingsConfigDict(
        env_file="env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # rutas base
    base_dir: Path = Path(__file__).resolve().parents[2]
    data_dir: Path = Path("data")
    raw_squad_file: Path = Path("dev-v2.0.json")

    # ollama
    ollama_base_url: str = "http://localhost:11434"
    ollama_timeout_s: float = 180.0

    # modelos diferenciados
    embedding_model: str = "nomic-embed-text"
    generation_model: str = "gemma2:9b"

    # parametros del llm (en relacion al avance 1)
    llm_temperature: float = 0.0
    llm_top_p: float = 1.0
    llm_top_k: int = 40
    llm_num_ctx: int = 2048
    llm_num_predict: int = 256
    llm_seed: int = 42

    # fragmentacion y recuperacion por defecto
    chunk_size_words: int = 60
    chunk_overlap_words: int = 15
    top_k: int = 3
    min_similarity: float = 0.35

    @property
    def resolved_data_dir(self) -> Path:
        return self.data_dir if self.data_dir.is_absolute() else self.base_dir / self.data_dir
    @property
    def raw_squad_path(self) -> Path:
        return self.raw_squad_file if self.raw_squad_file.is_absolute() else self.base_dir / self.raw_squad_file
    @property
    def corpus_dir(self) -> Path:
        return self.resolved_data_dir / "corpus"
    @property
    def docs_dir(self) -> Path:
        return self.corpus_dir / "docs"
    @property
    def eval_dir(self) -> Path:
        return self.resolved_data_dir / "eval"
    @property
    def chunks_dir(self) -> Path:
        return self.resolved_data_dir / "chunks"
    @property
    def index_dir(self) -> Path:
        return self.resolved_data_dir / "index"
    @property
    def llm_options(self) -> dict:
        return {
            "temperature": self.llm_temperature,
            "top_p": self.llm_top_p,
            "top_k": self.llm_top_k,
            "num_ctx": self.llm_num_ctx,
            "num_predict": self.llm_num_predict,
            "seed": self.llm_seed,
        }
settings = Settings()