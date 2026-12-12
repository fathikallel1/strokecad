"""Settings, from environment variables."""
import os
from dataclasses import dataclass, field

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
VERSION = "0.4.1"


def _default_data():
    return os.environ.get("STROKECAD_DATA") or os.path.join(os.path.expanduser("~"), "StrokeCAD")


@dataclass
class Settings:
    data_dir: str = field(default_factory=_default_data)
    models_dir: str = field(default_factory=lambda: os.environ.get("STROKECAD_MODELS", os.path.join(ROOT, "models")))
    model_dir: str = field(default_factory=lambda: os.environ.get("STROKECAD_MODEL", ""))   # optional single extra model
    default_model: str = field(default_factory=lambda: os.environ.get("STROKECAD_DEFAULT_MODEL", "isles22_nnunet"))
    symfp_dir: str = field(default_factory=lambda: os.environ.get("STROKECAD_SYMFP", os.path.join(ROOT, "models", "symfp")))
    frontend_dir: str = field(default_factory=lambda: os.environ.get("STROKECAD_FRONTEND", os.path.join(ROOT, "frontend", "dist")))
    initial_admin_password: str = field(default_factory=lambda: os.environ.get("STROKECAD_ADMIN_PASSWORD", "admin"))
    threads: int = field(default_factory=lambda: int(os.environ.get("STROKECAD_THREADS", "0")) or 0)
    institution: str = field(default_factory=lambda: os.environ.get("STROKECAD_INSTITUTION", ""))

    @property
    def db_url(self):
        return os.environ.get("STROKECAD_DB") or "sqlite:///" + os.path.join(self.data_dir, "strokecad.db")


settings = Settings()
