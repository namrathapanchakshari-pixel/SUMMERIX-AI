import sqlite3
import os
from getpass import getpass
from werkzeug.security import generate_password_hash

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(
    BASE_DIR, "runtime_state", "summarix.db"
)

connection = sqlite3.connect(DB_PATH)
connection.row_factory = sqlite3.Row

admins = connection.execute(
    "SELECT id, username FROM admins"
).fetchall()

if not admins:
    print("No admin account found.")
    connection.close()
    raise SystemExit

print("\nExisting admin accounts:")
for admin in admins:
    print(f"ID: {admin['id']} | Username: {admin['username']}")

username = input("\nEnter the admin username to reset: ").strip()

admin = connection.execute(
    "SELECT id FROM admins WHERE username = ?",
    (username,)
).fetchone()

if not admin:
    print("Username not found.")
    connection.close()
    raise SystemExit

password = getpass("Enter your new password: ")
confirm = getpass("Confirm your new password: ")

if len(password) < 8:
    print("Password must contain at least 8 characters.")
elif password != confirm:
    print("Passwords do not match.")
else:
    connection.execute(
        "UPDATE admins SET password = ? WHERE id = ?",
        (generate_password_hash(password), admin["id"])
    )
    connection.commit()
    print("\nAdmin password reset successfully!")

connection.close()