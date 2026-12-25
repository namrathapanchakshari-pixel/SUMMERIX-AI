import os
import sqlite3
import re


class DatabaseRow:
    def __init__(self, values, description):
        self._values = list(values)
        self._names = [column.name for column in (description or [])]

    def __getitem__(self, key):
        if isinstance(key, int):
            return self._values[key]
        if key in self._names:
            return self._values[self._names.index(key)]
        raise KeyError(key)

    def keys(self):
        return self._names

    def __iter__(self):
        return iter(self._values)

    def __len__(self):
        return len(self._values)

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default

    def __contains__(self, key):
        return key in self._names

    def __repr__(self):
        return repr(dict(self))


class PostgresCursor:
    def __init__(self, cursor):
        self._cursor = cursor
        self.lastrowid = None

    def fetchone(self):
        row = self._cursor.fetchone()
        if row is None:
            return None
        return DatabaseRow(row, self._cursor.description)

    def fetchall(self):
        return [
            DatabaseRow(row, self._cursor.description)
            for row in (self._cursor.fetchall() or [])
        ]

    def __iter__(self):
        return iter(self.fetchall())


class PostgresConnection:
    def __init__(self, database_url):
        import psycopg

        self._connection = psycopg.connect(database_url)
        self.lastrowid = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if exc_type:
            self._connection.rollback()
        else:
            self._connection.commit()
        self._connection.close()
        return False

    def close(self):
        self._connection.close()

    def commit(self):
        self._connection.commit()

    def rollback(self):
        self._connection.rollback()

    def execute(self, sql, params=()):
        sql = str(sql).strip()
        if sql.upper().startswith("PRAGMA TABLE_INFO"):
            table = sql.split("(", 1)[1].rstrip(")").strip().strip("'")
            cursor = self._connection.execute(
                """
                SELECT column_name AS name
                FROM information_schema.columns
                WHERE table_schema = 'public' AND table_name = %s
                ORDER BY ordinal_position
                """,
                (table,),
            )
            return PostgresCursor(cursor)

        sql = sql.replace("?", "%s")
        if re.search(r"INSERT\s+OR\s+IGNORE", sql, re.I):
            sql = re.sub(r"INSERT\s+OR\s+IGNORE", "INSERT", sql, flags=re.I)
            sql = sql.rstrip().rstrip(";") + " ON CONFLICT DO NOTHING"
        elif re.search(r"INSERT\s+OR\s+REPLACE", sql, re.I):
            sql = re.sub(r"INSERT\s+OR\s+REPLACE", "INSERT", sql, flags=re.I)
        should_return_id = (
            sql.lstrip().upper().startswith("INSERT")
            and "RETURNING" not in sql.upper()
            and " ON CONFLICT " not in sql.upper()
        )
        if should_return_id:
            sql = sql.rstrip().rstrip(";") + " RETURNING id"
        cursor = self._connection.execute(sql, tuple(params or ()) or None)
        wrapped = PostgresCursor(cursor)
        if should_return_id:
            inserted = cursor.fetchone()
            if inserted:
                wrapped.lastrowid = inserted[0]
        return wrapped

    def executescript(self, script):
        for statement in str(script).split(";"):
            statement = statement.strip()
            if statement:
                self.execute(statement)


def database_url():
    return os.getenv("DATABASE_URL")


def is_postgres():
    return bool(database_url())


def get_database():
    if is_postgres():
        return PostgresConnection(database_url())
    connection = sqlite3.connect(
        os.path.join(
            os.path.abspath(os.path.dirname(__file__)),
            "runtime_state",
            "summarix.db",
        ),
        timeout=15,
    )
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection
