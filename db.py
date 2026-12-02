import os, sqlite3, secrets, hashlib, hmac
from contextlib import contextmanager

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "campas.db")
SECRET_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reset_secret.key")


@contextmanager
def conn():
    c = sqlite3.connect(DB_PATH)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys = ON")
    try:
        yield c
        c.commit()
    finally:
        c.close()


def init_db():
    with conn() as c:
        c.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                first_name    TEXT NOT NULL,
                last_name     TEXT NOT NULL,
                role          TEXT NOT NULL DEFAULT 'learner',
                password_hash TEXT NOT NULL,
                salt          TEXT NOT NULL,
                created_at    TEXT NOT NULL DEFAULT (datetime('now'))
            );
            CREATE UNIQUE INDEX IF NOT EXISTS idx_users_name
                ON users (lower(first_name), lower(last_name));

            CREATE TABLE IF NOT EXISTS sessions (
                token      TEXT PRIMARY KEY,
                user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS results (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id     INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                passage_id  INTEGER NOT NULL,
                accuracy    REAL NOT NULL,
                result_json TEXT NOT NULL,
                created_at  TEXT NOT NULL DEFAULT (datetime('now'))
            );

            -- A sign-up that is waiting for its email code. The real account is
            -- only created after the code is entered correctly.
            CREATE TABLE IF NOT EXISTS pending_signups (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                email         TEXT NOT NULL,
                first_name    TEXT NOT NULL,
                last_name     TEXT NOT NULL,
                role          TEXT NOT NULL DEFAULT 'learner',
                password_hash TEXT NOT NULL,
                salt          TEXT NOT NULL,
                code_hash     TEXT NOT NULL,
                code_salt     TEXT NOT NULL,
                attempts      INTEGER NOT NULL DEFAULT 0,
                expires_at    INTEGER NOT NULL,
                created_at    INTEGER NOT NULL
            );
            CREATE UNIQUE INDEX IF NOT EXISTS idx_pending_email
                ON pending_signups (lower(email));

            -- One row per "forgot password" request. Times are Unix seconds.
            -- The code and the reset token are stored hashed, never in plain text.
            CREATE TABLE IF NOT EXISTS password_resets (
                id               INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id          INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                code_hash        TEXT NOT NULL,
                salt             TEXT NOT NULL,
                expires_at       INTEGER NOT NULL,
                attempts         INTEGER NOT NULL DEFAULT 0,
                code_used        INTEGER NOT NULL DEFAULT 0,
                token_hash       TEXT,
                token_expires_at INTEGER,
                token_used       INTEGER NOT NULL DEFAULT 0,
                created_at       INTEGER NOT NULL
            );
            """
        )

        # Migration: add the email column to an existing users table.
        cols = [r["name"] for r in c.execute("PRAGMA table_info(users)")]
        if "email" not in cols:
            c.execute("ALTER TABLE users ADD COLUMN email TEXT")
        # Migration: profile photo. Holds the time the photo was saved ("version"); NULL = no photo.
        if "avatar" not in cols:
            c.execute("ALTER TABLE users ADD COLUMN avatar TEXT")
        # Migration: remember (on the server) that consent was given and the photo screen was shown,
        # so each appears only once per account, on any phone.
        if "consent_at" not in cols:
            c.execute("ALTER TABLE users ADD COLUMN consent_at TEXT")
            c.execute("ALTER TABLE users ADD COLUMN guardian_name TEXT")
        if "photo_prompted" not in cols:
            c.execute("ALTER TABLE users ADD COLUMN photo_prompted INTEGER DEFAULT 0")
        # Migration: the learner's section (free text, e.g. "7-Rizal"). Teachers leave it empty.
        if "section" not in cols:
            c.execute("ALTER TABLE users ADD COLUMN section TEXT")
        pcols = [r["name"] for r in c.execute("PRAGMA table_info(pending_signups)")]
        if "section" not in pcols:
            c.execute("ALTER TABLE pending_signups ADD COLUMN section TEXT")

        # Migration: teacher review of the system's score.
        #   accuracy        = the system's (AI) score. It is never changed, so there is always an audit trail.
        #   review_status   = pending | approved | adjusted
        #   final_accuracy  = the score the teacher decided on (NULL until reviewed)
        rcols = [r["name"] for r in c.execute("PRAGMA table_info(results)")]
        if "review_status" not in rcols:
            c.execute("ALTER TABLE results ADD COLUMN review_status TEXT NOT NULL DEFAULT 'pending'")
        if "final_accuracy" not in rcols:
            c.execute("ALTER TABLE results ADD COLUMN final_accuracy REAL")
        if "teacher_comment" not in rcols:
            c.execute("ALTER TABLE results ADD COLUMN teacher_comment TEXT")
        if "reviewed_by" not in rcols:
            c.execute("ALTER TABLE results ADD COLUMN reviewed_by INTEGER")
        if "reviewed_at" not in rcols:
            c.execute("ALTER TABLE results ADD COLUMN reviewed_at TEXT")

        # Old accounts have no email (NULL), which is allowed; real emails must be unique.
        c.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_users_email "
            "ON users (lower(email)) WHERE email IS NOT NULL"
        )


def hash_password(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac(
        "sha256", password.encode(), bytes.fromhex(salt), 200_000
    ).hex()


def new_salt() -> str:
    return secrets.token_hex(16)


def check_password(password: str, salt: str, expected_hash: str) -> bool:
    return hmac.compare_digest(hash_password(password, salt), expected_hash)


def new_token() -> str:
    return secrets.token_urlsafe(32)


# ---------- reset codes / tokens ----------
def _server_secret() -> bytes:
    """A random key kept in reset_secret.key (created on first use)."""
    if not os.path.exists(SECRET_PATH):
        with open(SECRET_PATH, "w") as f:
            f.write(secrets.token_hex(32))
    with open(SECRET_PATH) as f:
        return f.read().strip().encode()


def hmac_hex(value: str) -> str:
    return hmac.new(_server_secret(), value.encode(), hashlib.sha256).hexdigest()