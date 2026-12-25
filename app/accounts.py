"""Account and session storage for local and hosted workspaces."""

import hashlib
import hmac
import os
import secrets
import sqlite3
import time
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from threading import Lock

from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError
from fastapi import APIRouter, HTTPException, Request, Response, status
from pydantic import BaseModel, Field

router = APIRouter(prefix="/api/account", tags=["Account"])
SESSION_COOKIE = "ecg_session"
SESSION_SECONDS = 12 * 3600
WINDOW_SECONDS = 900
HASHER = PasswordHasher(time_cost=2, memory_cost=19456, parallelism=1)
DUMMY_HASH = HASHER.hash(secrets.token_urlsafe(32))
SCHEMA_LOCK = Lock()
SCHEMA = (
    "CREATE TABLE IF NOT EXISTS accounts (handle TEXT PRIMARY KEY, password_hash TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS sessions (token_hash TEXT PRIMARY KEY, handle TEXT NOT NULL "
    "REFERENCES accounts(handle) ON DELETE CASCADE, expires BIGINT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS account_attempts (key TEXT PRIMARY KEY, expires BIGINT NOT NULL, "
    "attempts INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS review_cases (id TEXT PRIMARY KEY, account TEXT NOT NULL "
    "REFERENCES accounts(handle) ON DELETE CASCADE, title TEXT NOT NULL, source TEXT NOT NULL, "
    "model TEXT NOT NULL, beats INTEGER NOT NULL, flagged INTEGER NOT NULL, reviewed INTEGER NOT NULL, "
    "state TEXT NOT NULL, notes TEXT NOT NULL, updated BIGINT NOT NULL)",
    "CREATE INDEX IF NOT EXISTS review_cases_owner ON review_cases(account, updated)",
    "CREATE TABLE IF NOT EXISTS review_events (id TEXT PRIMARY KEY, case_id TEXT NOT NULL "
    "REFERENCES review_cases(id) ON DELETE CASCADE, event TEXT NOT NULL, detail TEXT NOT NULL, created BIGINT NOT NULL)",
    "CREATE INDEX IF NOT EXISTS review_events_case ON review_events(case_id, created)",
    "CREATE TABLE IF NOT EXISTS study_subjects (id TEXT PRIMARY KEY, account TEXT NOT NULL "
    "REFERENCES accounts(handle) ON DELETE CASCADE, code TEXT NOT NULL, UNIQUE(account, code))",
    "CREATE TABLE IF NOT EXISTS case_subjects (case_id TEXT PRIMARY KEY "
    "REFERENCES review_cases(id) ON DELETE CASCADE, subject_id TEXT NOT NULL "
    "REFERENCES study_subjects(id) ON DELETE CASCADE)",
)


class Credentials(BaseModel):
    username: str = Field(min_length=3, max_length=32, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]+$")
    password: str = Field(min_length=1, max_length=128)


class PasswordChange(BaseModel):
    password: str = Field(min_length=1, max_length=128)
    new_password: str = Field(min_length=12, max_length=128)


def settings():
    dsn = os.getenv("ECG_DATABASE_URL")
    if dsn:
        return dsn, True
    if os.getenv("VERCEL"):
        raise HTTPException(503, "Persistent account and review storage requires a database.")
    return os.getenv("ECG_ACCOUNT_DB", ".workspace/accounts.sqlite3"), False


@contextmanager
def connection(location, hosted):
    if hosted:
        import psycopg

        with psycopg.connect(location, connect_timeout=5) as db:
            yield lambda sql, params=(): db.execute(sql.replace("?", "%s"), params)
    else:
        path = Path(location)
        path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(path, timeout=5)
        try:
            with db:
                db.execute("PRAGMA foreign_keys = ON")
                yield db.execute
        finally:
            db.close()


@lru_cache
def initialize(location, hosted):
    with SCHEMA_LOCK, connection(location, hosted) as query:
        if hosted:
            query("SELECT pg_advisory_xact_lock(271943601)")
        for statement in SCHEMA:
            query(statement)


@contextmanager
def database():
    config = settings()
    initialize(*config)
    with connection(*config) as query:
        yield query


def token_hash(value):
    return hashlib.sha256(value.encode("ascii")).hexdigest()


def evaluation_key():
    if os.getenv("VERCEL") and not os.getenv("ECG_DATABASE_URL"):
        return os.getenv("ECG_EVALUATION_SESSION_KEY", "")
    return ""


def evaluation_signature(key, payload):
    return hmac.new(key.encode(), payload.encode(), hashlib.sha256).hexdigest()


def signed_in_user(request):
    token = request.cookies.get(SESSION_COOKIE, "")
    key = evaluation_key()
    if key:
        parts = token.split(".")
        if len(parts) != 3 or len(token) > 150 or not token.isascii():
            return None
        expires, nonce, signature = parts
        if not expires.isdecimal() or len(expires) > 12 or int(expires) <= time.time():
            return None
        expected = evaluation_signature(key, expires + "." + nonce)
        return "admin" if hmac.compare_digest(signature, expected) else None
    if len(token) != 43 or not token.isascii():
        return None
    with database() as query:
        row = query("SELECT handle FROM sessions WHERE token_hash = ? AND expires > ?",
                    (token_hash(token), int(time.time()))).fetchone()
    return row[0] if row else None


def same_origin_write(request):
    if request.headers.get("X-ECG-Request") != "1":
        raise HTTPException(403, "Open the workspace to make this account change.")


def limit_attempts(request, handle, action):
    now = int(time.time())
    ip = request.client.host if request.client else "unknown"
    keys = [(f"{action}:ip:{ip}", 30)]
    if action == "login":
        keys.append((f"{action}:user:{handle}", 10))
    with database() as query:
        query("DELETE FROM account_attempts WHERE expires <= ?", (now,))
        limited = False
        for value, maximum in keys:
            key = hashlib.sha256(value.encode()).hexdigest()
            row = query("INSERT INTO account_attempts (key, expires, attempts) VALUES (?, ?, 1) "
                        "ON CONFLICT(key) DO UPDATE SET attempts = account_attempts.attempts + 1 "
                        "RETURNING attempts, expires", (key, now + WINDOW_SECONDS)).fetchone()
            if row[0] > maximum:
                limited = True
                retry = max(1, row[1] - now)
    if limited:
        raise HTTPException(429, "Too many attempts. Try again later.", headers={"Retry-After": str(retry)})


def issue_session(request, response, handle):
    token = secrets.token_urlsafe(32)
    old = request.cookies.get(SESSION_COOKIE, "")
    now = int(time.time())
    with database() as query:
        query("DELETE FROM sessions WHERE expires <= ?", (now,))
        if len(old) == 43 and old.isascii():
            query("DELETE FROM sessions WHERE token_hash = ?", (token_hash(old),))
        query("INSERT INTO sessions (token_hash, handle, expires) VALUES (?, ?, ?)",
              (token_hash(token), handle, now + SESSION_SECONDS))
    response.set_cookie(SESSION_COOKIE, token, max_age=SESSION_SECONDS, httponly=True,
                        secure=request.url.scheme == "https" or bool(os.getenv("VERCEL")), samesite="lax")
    return {"username": handle}


@router.get("/session")
def session(request: Request):
    return {"username": signed_in_user(request), "evaluation": bool(evaluation_key())}


@router.post("/register", status_code=status.HTTP_201_CREATED)
def register(credentials: Credentials, request: Request, response: Response):
    same_origin_write(request)
    if evaluation_key():
        raise HTTPException(503, "Registration requires a database. Use the evaluation account.")
    handle = credentials.username.lower()
    if len(credentials.password) < 12:
        raise HTTPException(422, "Use a password with at least 12 characters.")
    limit_attempts(request, handle, "register")
    digest = HASHER.hash(credentials.password)
    with database() as query:
        inserted = query("INSERT INTO accounts (handle, password_hash) VALUES (?, ?) "
                         "ON CONFLICT(handle) DO NOTHING RETURNING handle", (handle, digest)).fetchone()
    if not inserted:
        raise HTTPException(409, "Choose a different username.")
    return issue_session(request, response, handle)


@router.post("/login")
def login(credentials: Credentials, request: Request, response: Response):
    same_origin_write(request)
    handle = credentials.username.lower()
    key = evaluation_key()
    if key:
        if handle != "admin" or not hmac.compare_digest(credentials.password.encode(), b"admin"):
            raise HTTPException(401, "Check your username and password.")
        payload = f"{int(time.time()) + SESSION_SECONDS}.{secrets.token_urlsafe(24)}"
        token = payload + "." + evaluation_signature(key, payload)
        response.set_cookie(SESSION_COOKIE, token, max_age=SESSION_SECONDS, httponly=True,
                            secure=True, samesite="lax")
        return {"username": handle, "evaluation": True}
    limit_attempts(request, handle, "login")
    with database() as query:
        row = query("SELECT password_hash FROM accounts WHERE handle = ?", (handle,)).fetchone()
    try:
        HASHER.verify(row[0] if row else DUMMY_HASH, credentials.password)
    except VerifyMismatchError:
        raise HTTPException(401, "Check your username and password.") from None
    if not row:
        raise HTTPException(401, "Check your username and password.")
    return issue_session(request, response, handle)


@router.post("/password")
def change_password(credentials: PasswordChange, request: Request, response: Response):
    same_origin_write(request)
    if evaluation_key():
        raise HTTPException(503, "Password changes require a database.")
    handle = signed_in_user(request)
    if handle is None:
        raise HTTPException(401, "Sign in before changing the password.")
    limit_attempts(request, handle, "login")
    with database() as query:
        previous = query("SELECT password_hash FROM accounts WHERE handle = ?", (handle,)).fetchone()[0]
    try:
        HASHER.verify(previous, credentials.password)
    except VerifyMismatchError:
        raise HTTPException(401, "The current password was incorrect.") from None
    replacement = HASHER.hash(credentials.new_password)
    with database() as query:
        updated = query("UPDATE accounts SET password_hash = ? WHERE handle = ? AND password_hash = ? RETURNING handle",
                        (replacement, handle, previous)).fetchone()
        if not updated:
            raise HTTPException(409, "The account changed. Sign in again.")
        query("DELETE FROM sessions WHERE handle = ?", (handle,))
    return issue_session(request, response, handle)


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(request: Request, response: Response):
    same_origin_write(request)
    token = request.cookies.get(SESSION_COOKIE, "")
    if not evaluation_key() and len(token) == 43 and token.isascii():
        with database() as query:
            query("DELETE FROM sessions WHERE token_hash = ?", (token_hash(token),))
    response.delete_cookie(SESSION_COOKIE, httponly=True, samesite="lax",
                           secure=request.url.scheme == "https" or bool(os.getenv("VERCEL")))
