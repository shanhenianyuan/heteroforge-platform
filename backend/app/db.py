import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, DeclarativeBase
from .config import DB_URL

is_sqlite = DB_URL.startswith("sqlite")
connect_args = {"check_same_thread": False} if is_sqlite else {}
engine_options = {"connect_args": connect_args, "pool_pre_ping": True}
# Keep process-local connection pools explicit. The low-priority policy learner is
# configured with a smaller pool in Compose so it cannot consume API/Agent DB slots.
if not is_sqlite:
    engine_options.update({
        "pool_size": max(1, min(64, int(os.getenv("HETEROFORGE_DB_POOL_SIZE", "5")))),
        "max_overflow": max(0, min(64, int(os.getenv("HETEROFORGE_DB_MAX_OVERFLOW", "5")))),
        "pool_timeout": max(1, min(60, int(os.getenv("HETEROFORGE_DB_POOL_TIMEOUT_SECONDS", "10")))),
        "pool_recycle": max(60, int(os.getenv("HETEROFORGE_DB_POOL_RECYCLE_SECONDS", "1800"))),
    })
engine = create_engine(DB_URL, **engine_options)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

class Base(DeclarativeBase):
    pass

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
