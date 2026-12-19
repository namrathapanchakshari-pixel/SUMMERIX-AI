"""Create an admin account or reset an existing admin password.

Run this only in the same environment as the app's SQLite database.
"""

import argparse
import sqlite3
from datetime import datetime
from getpass import getpass
from pathlib import Path

from werkzeug.security import generate_password_hash


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATABASE = PROJECT_DIR / "runtime_state" / "summarix.db"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DATABASE,
        help="SQLite database path (defaults to runtime_state/summarix.db)",
    )
    args = parser.parse_args()
    database_path = args.db.expanduser().resolve()

    if not database_path.is_file():
        raise SystemExit(
            f"Database not found: {database_path}\n"
            "Start the app once in this environment, then run this script again."
        )

    with sqlite3.connect(database_path) as connection:
        connection.execute(
            """CREATE TABLE IF NOT EXISTS admins (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password TEXT NOT NULL,
                created_at TEXT NOT NULL
            )"""
        )
        usernames = [
            row[0]
            for row in connection.execute(
                "SELECT username FROM admins ORDER BY id"
            )
        ]

        if usernames:
            print("Existing admin usernames: " + ", ".join(usernames))
            default_username = usernames[0]
        else:
            print("No admin account exists yet; this will create the first one.")
            default_username = "admin"

        username = input(
            f"Admin username [{default_username}]: "
        ).strip() or default_username
        if len(username) > 80:
            raise SystemExit("Username must be 80 characters or fewer.")

        while True:
            password = getpass("New admin password (12+ characters): ")
            confirmation = getpass("Confirm new password: ")
            if len(password) < 12:
                print("Use at least 12 characters.")
            elif password != confirmation:
                print("Passwords did not match. Try again.")
            else:
                break

        password_hash = generate_password_hash(password)
        existing = connection.execute(
            "SELECT id FROM admins WHERE username = ?", (username,)
        ).fetchone()

        if existing:
            connection.execute(
                "UPDATE admins SET password = ? WHERE username = ?",
                (password_hash, username),
            )
            action = "reset"
        else:
            connection.execute(
                "INSERT INTO admins (username, password, created_at) "
                "VALUES (?, ?, ?)",
                (username, password_hash, datetime.now().isoformat(timespec="seconds")),
            )
            action = "created"

    print(f"Admin account {action}. Sign in at /admin/login as '{username}'.")


if __name__ == "__main__":
    main()
