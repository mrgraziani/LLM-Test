import logging

import psycopg

logger = logging.getLogger(__name__)


async def check_database_health(database_url: str) -> bool:
    try:
        async with await psycopg.AsyncConnection.connect(
            database_url,
            connect_timeout=3,
        ) as conn:
            async with conn.cursor() as cur:
                await cur.execute("SELECT 1")
                row = await cur.fetchone()
                return row is not None and row[0] == 1
    except Exception:
        logger.warning("db.healthcheck_failed", exc_info=True)
        return False
