from pathlib import Path
import os

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.getenv("HETEROFORGE_DATA_DIR", BASE_DIR / "data"))
UPLOAD_DIR = DATA_DIR / "uploads"
ARTIFACT_DIR = DATA_DIR / "artifacts"
DB_URL = os.getenv("HETEROFORGE_DATABASE_URL", f"sqlite:///{DATA_DIR / 'heteroforge.db'}")
APP_ENV = os.getenv("HETEROFORGE_ENV", "development")
CORS_ORIGINS = [x.strip() for x in os.getenv("HETEROFORGE_CORS_ORIGINS", "http://localhost:5173,http://localhost:8080").split(",") if x.strip()]

DATA_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
