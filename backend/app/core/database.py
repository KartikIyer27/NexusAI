import psycopg

from psycopg.rows import dict_row

from backend.app.core.config import settings


def get_connection():

    if settings.db_password is None:

        raise RuntimeError(
            "DB_PASSWORD is not configured in .env"
        )

    return psycopg.connect(
        host=settings.db_host,
        port=settings.db_port,
        dbname=settings.db_name,
        user=settings.db_user,
        password=settings.db_password.get_secret_value(),
        connect_timeout=5,
        row_factory=dict_row,
    )