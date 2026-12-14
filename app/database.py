"""Async SQLAlchemy engine and session handling for SQLite."""

from sqlalchemy import event
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

# How long to wait if another program, such as a database viewer, is holding the lock.
LOCK_TIMEOUT_SECONDS = 30


class Base(DeclarativeBase):
    pass


def enable_wal(connection, _) -> None:
    """Use write-ahead logging, which makes commits cheaper and lets other programs read."""
    cursor = connection.cursor()
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.close()


class Database:
    def __init__(self, url: str) -> None:
        # SQLite allows one writer at a time. With several connections, concurrent requests
        # compete for that slot and some fail with "database is locked"; with a single
        # connection they queue for it in order.
        self.engine = create_async_engine(
            url,
            pool_size=1,
            max_overflow=0,
            connect_args={"timeout": LOCK_TIMEOUT_SECONDS},
        )
        event.listen(self.engine.sync_engine, "connect", enable_wal)
        self.session_factory = async_sessionmaker(self.engine, expire_on_commit=False)

    async def create_tables(self) -> None:
        async with self.engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)

    async def dispose(self) -> None:
        await self.engine.dispose()
