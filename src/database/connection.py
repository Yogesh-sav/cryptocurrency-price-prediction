import os
import logging
from contextlib import contextmanager
from sqlalchemy import create_engine, event, pool, text
from sqlalchemy.orm import sessionmaker, Session
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# Database configuration
DB_USER = os.getenv("DB_USER", "root")
DB_PASSWORD = os.getenv("DB_PASSWORD", "root")
DB_HOST = os.getenv("DB_HOST", "crypto-mariadb")
DB_PORT = os.getenv("DB_PORT", "3306")
DB_NAME = os.getenv("DB_NAME", "crypto_mlops")
DB_POOL_SIZE = int(os.getenv("DB_POOL_SIZE", "5"))
DB_MAX_OVERFLOW = int(os.getenv("DB_MAX_OVERFLOW", "10"))

DATABASE_URL = (
    f"mysql+pymysql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
    "?charset=utf8mb4"
)

# Create engine with connection pooling optimized for ColumnStore
engine = create_engine(
    DATABASE_URL,
    pool_size=DB_POOL_SIZE,
    max_overflow=DB_MAX_OVERFLOW,
    pool_pre_ping=True,  # Verify connections before using
    pool_recycle=3600,   # Recycle connections after 1 hour
    echo=False,          # Set True for SQL debugging
    echo_pool=False,
    isolation_level="READ COMMITTED",
)

# Configure connection pool event handlers
@event.listens_for(engine, "connect")
def set_timezone(dbapi_conn, connection_record):
    """Set timezone and strict SQL mode only for the project MariaDB engine.

    This listener must be attached to the project MariaDB engine only.
    Do not attach it globally to sqlalchemy.pool.Pool because Airflow uses
    PostgreSQL for metadata, and PostgreSQL does not support MariaDB commands
    such as SET SESSION time_zone or SET SESSION sql_mode.
    """
    cursor = dbapi_conn.cursor()
    cursor.execute("SET SESSION time_zone = '+00:00'")
    cursor.execute("SET SESSION sql_mode = 'STRICT_TRANS_TABLES'")
    cursor.close()

@event.listens_for(engine, "engine_disposed")
def receive_engine_disposed(engine):
    """Log when engine is disposed."""
    logger.info("Database engine disposed")

# Session factory
SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
    expire_on_commit=False,
)

def get_engine():
    """Get SQLAlchemy engine instance."""
    return engine

def get_session() -> Session:
    """Get database session."""
    return SessionLocal()

@contextmanager
def get_db_context():
    """Context manager for database sessions."""
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception as e:
        session.rollback()
        logger.error(f"Database error: {e}")
        raise
    finally:
        session.close()

def check_connection(max_retries: int = 3) -> bool:
    """
    Check if database connection is alive.

    Args:
        max_retries: Number of connection attempts

    Returns:
        True if connection successful, False otherwise
    """
    for attempt in range(max_retries):
        try:
            with get_db_context() as session:
                session.execute(text("SELECT 1"))
                logger.info("Database connection successful")
                return True
        except Exception as e:
            logger.warning(f"Connection attempt {attempt + 1}/{max_retries} failed: {e}")
            if attempt == max_retries - 1:
                logger.error("Database connection failed after all retries")
                return False
    return False

def test_columnstore_support() -> bool:
    """Check if ColumnStore engine is available."""
    try:
        with get_db_context() as session:
            result = session.execute(
                text("SHOW ENGINES")
            ).fetchall()
            engines = [row[0].upper() for row in result]
            if "COLUMNSTORE" in engines:
                logger.info("ColumnStore engine detected")
                return True
            else:
                logger.warning("ColumnStore engine NOT found. Available engines: " +
                             ", ".join(engines))
                return False
    except Exception as e:
        logger.error(f"Error checking ColumnStore: {e}")
        return False

def get_pool_status():
    """Get database connection pool statistics."""
    pool_obj = engine.pool
    if hasattr(pool_obj, 'size'):
        return {
            "pool_size": pool_obj.size(),
            "checked_in": pool_obj.checkedin(),
            "checked_out": pool_obj.checkedout(),
            "overflow": pool_obj.overflow(),
            "total": pool_obj.size() + pool_obj.overflow(),
        }
    return None

