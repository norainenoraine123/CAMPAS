import os, json, tempfile, shutil, sqlite3
from typing import List, Optional
from fastapi import FastAPI, UploadFile, File, Form, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from recognizer_landmarks import recognize_fsl
from compare import compare_passage
from passages import PASSAGES, GLOSSES   # PASSAGES: text to read; GLOSSES: signs to score
import os, re, time, secrets, json, tempfile, shutil, sqlite3
import db
import mailer
import cv2
import numpy as np
import csv, threading
from datetime import datetime
from review import register as register_review, RESULT_SELECT, result_row_json

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class LogAssessRequests:
    """Prints one line the moment an /assess request arrives (before the upload is read).
    If a phone's upload dies halfway, uvicorn writes nothing, but this line still shows it arrived."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["path"].startswith("/assess"):
            size = dict(scope["headers"]).get(b"content-length", b"unknown (chunked)").decode()
            who = scope["client"][0] if scope.get("client") else "?"
            print(f"[REQ] {scope['method']} {scope['path']} from {who}, upload size {size} bytes", flush=True)
        await self.app(scope, receive, send)


app.add_middleware(LogAssessRequests)


@app.on_event("startup")
def startup():
    db.init_db()


# ---------------- helpers ----------------
# Profile photos are saved as small square JPEGs in the "avatars" folder.
AVATAR_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "avatars")
os.makedirs(AVATAR_DIR, exist_ok=True)
AVATAR_SIZE = 256                       # pixels (square)
AVATAR_MAX_BYTES = 8 * 1024 * 1024      # refuse uploads bigger than 8 MB


def avatar_path(user_id):
    return os.path.join(AVATAR_DIR, f"{int(user_id)}.jpg")


def avatar_url(user_id, version):
    """Path the app uses to load the photo (the ?v= makes the phone reload it after a change)."""
    return f"/avatars/{user_id}?v={version}" if version else None


def user_json(row, token):
    return {
        "id": row["id"],
        "firstName": row["first_name"],
        "lastName": row["last_name"],
        "email": row["email"],
        "role": row["role"],
        "avatarUrl": avatar_url(row["id"], row["avatar"]),
        "consented": bool(row["consent_at"]),
        "guardianName": row["guardian_name"],
        "photoPrompted": bool(row["photo_prompted"]),
        "section": row["section"] or "",
        "token": token,
    }


def user_from_header(authorization: Optional[str]):
    """Returns the user row for 'Authorization: Bearer <token>', or None."""
    if not authorization or not authorization.lower().startswith("bearer "):
        return None
    token = authorization.split(" ", 1)[1].strip()
    with db.conn() as c:
        return c.execute(
            "SELECT u.* FROM sessions s JOIN users u ON u.id = s.user_id WHERE s.token = ?",
            (token,),
        ).fetchone()


# ---------------- auth ----------------
EMAIL_RE = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")


def clean_email(raw: str) -> str:
    e = (raw or "").strip().lower()
    if len(e) > 254 or not EMAIL_RE.match(e):
        raise HTTPException(400, "Please enter a valid email address.")
    return e


class SignUpBody(BaseModel):
    first_name: str
    last_name: str
    email: str
    password: str
    role: str = "learner"          # learner | teacher
    section: str = ""              # learners only, typed freely (e.g. "7-Rizal")


def clean_section(raw: str) -> str:
    """Trim, collapse extra spaces, limit the length."""
    return " ".join((raw or "").split())[:40]


class SignUpVerifyBody(BaseModel):
    email: str
    code: str


class LoginBody(BaseModel):
    email: str
    password: str


SIGNUP_CODE_TTL = 10 * 60       # sign-up code valid for 10 minutes
SIGNUP_MAX_ATTEMPTS = 5         # wrong guesses allowed per code
SIGNUP_RESEND_WAIT = 30         # seconds between code requests


# Step 1: check the details, e-mail a 6-digit code. NO account is created yet.
@app.post("/signup/request")
def signup_request(body: SignUpBody):
    first, last = body.first_name.strip(), body.last_name.strip()
    email = clean_email(body.email)
    role = body.role if body.role in ("learner", "teacher") else "learner"
    if not first or not last:
        raise HTTPException(400, "Please enter your first and last name.")
    if len(body.password) < 8:
        raise HTTPException(400, "Password must be at least 8 characters.")
    section = clean_section(body.section) if role == "learner" else ""
    if role == "learner" and not section:
        raise HTTPException(400, "Please enter your section.")

    now = int(time.time())
    salt = db.new_salt()
    code = f"{secrets.randbelow(1_000_000):06d}"
    code_salt = db.new_salt()
    with db.conn() as c:
        if c.execute(
            "SELECT 1 FROM users WHERE lower(first_name)=lower(?) AND lower(last_name)=lower(?)",
            (first, last),
        ).fetchone():
            raise HTTPException(409, "An account with that name already exists. Try logging in.")
        if c.execute("SELECT 1 FROM users WHERE lower(email)=?", (email,)).fetchone():
            raise HTTPException(409, "An account with that email already exists.")
        last_try = c.execute(
            "SELECT created_at FROM pending_signups WHERE lower(email)=?", (email,)
        ).fetchone()
        if last_try and now - last_try["created_at"] < SIGNUP_RESEND_WAIT:
            raise HTTPException(429, "Please wait a few seconds before asking for another code.")
        c.execute("DELETE FROM pending_signups WHERE expires_at < ?", (now,))
        c.execute("DELETE FROM pending_signups WHERE lower(email)=?", (email,))
        c.execute(
            "INSERT INTO pending_signups (email, first_name, last_name, role, section, password_hash, salt, "
            "code_hash, code_salt, expires_at, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                email, first, last, role, section,
                db.hash_password(body.password, salt), salt,
                db.hmac_hex(f"{code_salt}:{code}"), code_salt,
                now + SIGNUP_CODE_TTL, now,
            ),
        )
    try:
        mailer.send_signup_code(email, code)
    except Exception as e:
        print("Could not send sign-up email:", e, flush=True)
        with db.conn() as c:                       # let the user try again right away
            c.execute("DELETE FROM pending_signups WHERE lower(email)=?", (email,))
        raise HTTPException(500, "We couldn't send the email. Check the address and try again.")
    return {"ok": True}


# Step 2: the code is correct -> create the account and log the user in.
@app.post("/signup/verify")
def signup_verify(body: SignUpVerifyBody):
    email = clean_email(body.email)
    code = (body.code or "").strip()
    if not re.fullmatch(r"\d{6}", code):
        raise HTTPException(400, "Enter the 6-digit code.")
    now = int(time.time())
    with db.conn() as c:
        p = c.execute(
            "SELECT * FROM pending_signups WHERE lower(email)=?", (email,)
        ).fetchone()
        if not p:
            raise HTTPException(400, "No sign-up is waiting for this email. Please sign up again.")
        if now > p["expires_at"]:
            c.execute("DELETE FROM pending_signups WHERE id=?", (p["id"],))
            c.commit()
            raise HTTPException(400, "That code has expired. Please request a new one.")
        if p["attempts"] >= SIGNUP_MAX_ATTEMPTS:
            c.execute("DELETE FROM pending_signups WHERE id=?", (p["id"],))
            c.commit()
            raise HTTPException(400, "Too many wrong tries. Please request a new code.")
        if not hmac_ok(db.hmac_hex(f"{p['code_salt']}:{code}"), p["code_hash"]):
            c.execute("UPDATE pending_signups SET attempts=attempts+1 WHERE id=?", (p["id"],))
            c.commit()
            left = SIGNUP_MAX_ATTEMPTS - (p["attempts"] + 1)
            if left <= 0:
                c.execute("DELETE FROM pending_signups WHERE id=?", (p["id"],))
                c.commit()
                raise HTTPException(400, "Too many wrong tries. Please request a new code.")
            raise HTTPException(400, f"Wrong code. {left} {'try' if left == 1 else 'tries'} left.")

        try:
            cur = c.execute(
                "INSERT INTO users (first_name, last_name, email, role, section, password_hash, salt) "
                "VALUES (?,?,?,?,?,?,?)",
                (p["first_name"], p["last_name"], p["email"], p["role"], p["section"] or "",
                 p["password_hash"], p["salt"]),
            )
        except sqlite3.IntegrityError:
            c.execute("DELETE FROM pending_signups WHERE id=?", (p["id"],))
            c.commit()
            raise HTTPException(409, "An account with that name or email already exists.")
        c.execute("DELETE FROM pending_signups WHERE id=?", (p["id"],))
        token = db.new_token()
        c.execute("INSERT INTO sessions (token, user_id) VALUES (?,?)", (token, cur.lastrowid))
        row = c.execute("SELECT * FROM users WHERE id=?", (cur.lastrowid,)).fetchone()
    return user_json(row, token)


@app.post("/login")
def login(body: LoginBody):
    email = (body.email or "").strip().lower()
    with db.conn() as c:
        row = c.execute("SELECT * FROM users WHERE lower(email)=?", (email,)).fetchone()
        if not row or not db.check_password(body.password, row["salt"], row["password_hash"]):
            raise HTTPException(401, "Wrong email or password.")
        token = db.new_token()
        c.execute("INSERT INTO sessions (token, user_id) VALUES (?,?)", (token, row["id"]))
    return user_json(row, token)


@app.get("/me")
def me(authorization: Optional[str] = Header(None)):
    row = user_from_header(authorization)
    if not row:
        raise HTTPException(401, "Not logged in.")
    return user_json(row, authorization.split(" ", 1)[1].strip())


# ---------------- account ----------------
def require_user(authorization: Optional[str]):
    """Returns (user row, token) or raises 401."""
    row = user_from_header(authorization)
    if not row:
        raise HTTPException(401, "Not logged in.")
    return row, authorization.split(" ", 1)[1].strip()


class ConsentBody(BaseModel):
    guardian_name: str


class GuardianBody(BaseModel):
    guardian_name: str
    password: str


class ProfileBody(BaseModel):
    first_name: str
    last_name: str
    section: Optional[str] = None   # learners only; None = leave it as it is


class PasswordBody(BaseModel):
    current_password: str
    new_password: str


class DeleteBody(BaseModel):
    password: str


@app.post("/account/profile")
def update_profile(body: ProfileBody, authorization: Optional[str] = Header(None)):
    row, token = require_user(authorization)
    first, last = body.first_name.strip(), body.last_name.strip()
    if not first or not last:
        raise HTTPException(400, "Please enter your first and last name.")
    try:
        with db.conn() as c:
            clash = c.execute(
                "SELECT 1 FROM users WHERE lower(first_name)=lower(?) AND lower(last_name)=lower(?) AND id<>?",
                (first, last, row["id"]),
            ).fetchone()
            if clash:
                raise HTTPException(409, "Another account already uses that name.")
            c.execute("UPDATE users SET first_name=?, last_name=? WHERE id=?", (first, last, row["id"]))
            if row["role"] == "learner" and body.section is not None:
                section = clean_section(body.section)
                if not section:
                    raise HTTPException(400, "Please enter your section.")
                c.execute("UPDATE users SET section=? WHERE id=?", (section, row["id"]))
            new_row = c.execute("SELECT * FROM users WHERE id=?", (row["id"],)).fetchone()
    except sqlite3.IntegrityError:
        raise HTTPException(409, "Another account already uses that name.")
    return user_json(new_row, token)


@app.post("/account/password")
def change_password(body: PasswordBody, authorization: Optional[str] = Header(None)):
    row, token = require_user(authorization)
    if not db.check_password(body.current_password, row["salt"], row["password_hash"]):
        raise HTTPException(401, "Your current password is wrong.")
    if len(body.new_password) < 8:
        raise HTTPException(400, "New password must be at least 8 characters.")
    salt = db.new_salt()
    with db.conn() as c:
        c.execute(
            "UPDATE users SET password_hash=?, salt=? WHERE id=?",
            (db.hash_password(body.new_password, salt), salt, row["id"]),
        )
        # sign out every OTHER phone; this one stays logged in
        c.execute("DELETE FROM sessions WHERE user_id=? AND token<>?", (row["id"], token))
    return {"ok": True}


@app.post("/account/delete")
def delete_account(body: DeleteBody, authorization: Optional[str] = Header(None)):
    row, _ = require_user(authorization)
    if not db.check_password(body.password, row["salt"], row["password_hash"]):
        raise HTTPException(401, "That password is wrong.")
    with db.conn() as c:
        c.execute("DELETE FROM results WHERE user_id=?", (row["id"],))
        c.execute("DELETE FROM sessions WHERE user_id=?", (row["id"],))
        c.execute("DELETE FROM users WHERE id=?", (row["id"],))
    try:
        os.remove(avatar_path(row["id"]))          # delete the profile photo too
    except FileNotFoundError:
        pass
    return {"ok": True}


# ---------------- profile photo ----------------
@app.post("/account/avatar")
async def upload_avatar(
    file: UploadFile = File(...),
    authorization: Optional[str] = Header(None),
):
    """Saves the logged-in user's profile photo (cropped to a square, resized, re-encoded)."""
    row, token = require_user(authorization)
    data = await file.read()
    if len(data) > AVATAR_MAX_BYTES:
        raise HTTPException(413, "That photo is too big. Please choose a smaller one.")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "That file isn't a picture. Please choose a JPG or PNG photo.")
    h, w = img.shape[:2]
    side = min(h, w)
    y, x = (h - side) // 2, (w - side) // 2
    img = cv2.resize(img[y:y + side, x:x + side], (AVATAR_SIZE, AVATAR_SIZE), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise HTTPException(400, "We couldn't read that photo. Please try another one.")
    with open(avatar_path(row["id"]), "wb") as f:
        f.write(buf.tobytes())
    version = str(int(time.time()))
    with db.conn() as c:
        c.execute("UPDATE users SET avatar=?, photo_prompted=1 WHERE id=?", (version, row["id"]))
        new_row = c.execute("SELECT * FROM users WHERE id=?", (row["id"],)).fetchone()
    return user_json(new_row, token)


@app.post("/account/consent")
def record_consent(body: ConsentBody, authorization: Optional[str] = Header(None)):
    """Saves that a parent/guardian agreed (only the first time counts)."""
    row, token = require_user(authorization)
    name = body.guardian_name.strip()
    if len(name) < 2:
        raise HTTPException(400, "Please enter the parent or guardian's name.")
    with db.conn() as c:
        c.execute(
            "UPDATE users SET consent_at=datetime('now'), guardian_name=? WHERE id=? AND consent_at IS NULL",
            (name, row["id"]),
        )
        new_row = c.execute("SELECT * FROM users WHERE id=?", (row["id"],)).fetchone()
    return user_json(new_row, token)


@app.post("/account/guardian")
def change_guardian(body: GuardianBody, authorization: Optional[str] = Header(None)):
    """Changes the parent/guardian named in the consent form (needs the account password)."""
    row, token = require_user(authorization)
    if row["role"] != "learner":
        raise HTTPException(403, "Only learners have a parental consent form.")
    name = body.guardian_name.strip()
    if len(name) < 2:
        raise HTTPException(400, "Please enter the parent or guardian's name.")
    if not db.check_password(body.password, row["salt"], row["password_hash"]):
        raise HTTPException(401, "That password is wrong.")
    with db.conn() as c:
        c.execute(
            "UPDATE users SET guardian_name=?, consent_at=COALESCE(consent_at, datetime('now')) WHERE id=?",
            (name, row["id"]),
        )
        new_row = c.execute("SELECT * FROM users WHERE id=?", (row["id"],)).fetchone()
    return user_json(new_row, token)


@app.post("/account/photo-prompted")
def photo_prompted(authorization: Optional[str] = Header(None)):
    """The profile-photo screen was shown (added or skipped): don't show it again."""
    row, token = require_user(authorization)
    with db.conn() as c:
        c.execute("UPDATE users SET photo_prompted=1 WHERE id=?", (row["id"],))
        new_row = c.execute("SELECT * FROM users WHERE id=?", (row["id"],)).fetchone()
    return user_json(new_row, token)


@app.delete("/account/avatar")
def remove_avatar(authorization: Optional[str] = Header(None)):
    row, token = require_user(authorization)
    try:
        os.remove(avatar_path(row["id"]))
    except FileNotFoundError:
        pass
    with db.conn() as c:
        c.execute("UPDATE users SET avatar=NULL WHERE id=?", (row["id"],))
        new_row = c.execute("SELECT * FROM users WHERE id=?", (row["id"],)).fetchone()
    return user_json(new_row, token)


@app.get("/avatars/{user_id}")
def get_avatar(user_id: int, authorization: Optional[str] = Header(None)):
    """A photo can only be seen by its owner or by a teacher."""
    me, _ = require_user(authorization)
    if me["id"] != user_id and me["role"] != "teacher":
        raise HTTPException(403, "Not allowed.")
    path = avatar_path(user_id)
    if not os.path.exists(path):
        raise HTTPException(404, "No photo.")
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"})


@app.post("/logout")
def logout(authorization: Optional[str] = Header(None)):
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization.split(" ", 1)[1].strip()
        with db.conn() as c:
            c.execute("DELETE FROM sessions WHERE token=?", (token,))
    return {"ok": True}

# ---------------- forgot password ----------------
RESET_CODE_TTL = 10 * 60        # code valid for 10 minutes
RESET_TOKEN_TTL = 10 * 60       # after verifying, 10 minutes to choose a new password
RESET_MAX_ATTEMPTS = 5          # wrong guesses allowed per code
RESET_RESEND_WAIT = 30          # seconds between code requests


class ForgotBody(BaseModel):
    email: str


class VerifyCodeBody(BaseModel):
    email: str
    code: str


class ResetBody(BaseModel):
    email: str
    reset_token: str
    new_password: str


def _user_by_email(c, email):
    row = c.execute("SELECT id FROM users WHERE lower(email)=?", (email,)).fetchone()
    if not row:
        raise HTTPException(404, "No account found with that email.")
    return row


@app.post("/auth/forgot-password")
def forgot_password(body: ForgotBody):
    email = clean_email(body.email)
    now = int(time.time())
    with db.conn() as c:
        user = _user_by_email(c, email)
        last = c.execute(
            "SELECT created_at FROM password_resets WHERE user_id=? ORDER BY id DESC LIMIT 1",
            (user["id"],),
        ).fetchone()
        if last and now - last["created_at"] < RESET_RESEND_WAIT:
            raise HTTPException(429, "Please wait a few seconds before asking for another code.")
        # a new request cancels every older code and reset session
        c.execute(
            "UPDATE password_resets SET code_used=1, token_used=1 WHERE user_id=?",
            (user["id"],),
        )
        code = f"{secrets.randbelow(1_000_000):06d}"
        salt = db.new_salt()
        c.execute(
            "INSERT INTO password_resets (user_id, code_hash, salt, expires_at, created_at) "
            "VALUES (?,?,?,?,?)",
            (user["id"], db.hmac_hex(f"{salt}:{code}"), salt, now + RESET_CODE_TTL, now),
        )
    try:
        mailer.send_reset_code(email, code)
    except Exception as e:
        print("Could not send reset email:", e, flush=True)
        raise HTTPException(500, "We couldn't send the email. Please try again.")
    return {"ok": True}


@app.post("/auth/verify-reset-code")
def verify_reset_code(body: VerifyCodeBody):
    email = clean_email(body.email)
    code = (body.code or "").strip()
    if not re.fullmatch(r"\d{6}", code):
        raise HTTPException(400, "Enter the 6-digit code.")
    now = int(time.time())
    with db.conn() as c:
        user = _user_by_email(c, email)
        row = c.execute(
            "SELECT * FROM password_resets WHERE user_id=? AND code_used=0 "
            "ORDER BY id DESC LIMIT 1",
            (user["id"],),
        ).fetchone()
        if not row:
            raise HTTPException(400, "That code is no longer valid. Please request a new one.")

        if now > row["expires_at"]:
            c.execute("UPDATE password_resets SET code_used=1 WHERE id=?", (row["id"],))
            c.commit()                       # keep this change even though we raise below
            raise HTTPException(400, "That code has expired. Please request a new one.")

        if row["attempts"] >= RESET_MAX_ATTEMPTS:
            c.execute("UPDATE password_resets SET code_used=1 WHERE id=?", (row["id"],))
            c.commit()
            raise HTTPException(400, "Too many wrong tries. Please request a new code.")

        if not hmac_ok(db.hmac_hex(f"{row['salt']}:{code}"), row["code_hash"]):
            c.execute("UPDATE password_resets SET attempts=attempts+1 WHERE id=?", (row["id"],))
            c.commit()
            left = RESET_MAX_ATTEMPTS - (row["attempts"] + 1)
            if left <= 0:
                c.execute("UPDATE password_resets SET code_used=1 WHERE id=?", (row["id"],))
                c.commit()
                raise HTTPException(400, "Too many wrong tries. Please request a new code.")
            raise HTTPException(400, f"Wrong code. {left} {'try' if left == 1 else 'tries'} left.")

        # correct: burn the code (single use) and hand out a short-lived reset token
        token = db.new_token()
        c.execute(
            "UPDATE password_resets SET code_used=1, token_hash=?, token_expires_at=? WHERE id=?",
            (db.hmac_hex(token), now + RESET_TOKEN_TTL, row["id"]),
        )
    return {"reset_token": token}


def hmac_ok(a: str, b: str) -> bool:
    import hmac as _h
    return _h.compare_digest(a, b)


@app.post("/auth/reset-password")
def reset_password(body: ResetBody):
    email = clean_email(body.email)
    if len(body.new_password) < 8:
        raise HTTPException(400, "Password must be at least 8 characters.")
    now = int(time.time())
    with db.conn() as c:
        user = _user_by_email(c, email)
        row = c.execute(
            "SELECT * FROM password_resets WHERE user_id=? AND code_used=1 AND token_used=0 "
            "AND token_hash=? ORDER BY id DESC LIMIT 1",
            (user["id"], db.hmac_hex(body.reset_token or "")),
        ).fetchone()
        if not row or now > (row["token_expires_at"] or 0):
            raise HTTPException(400, "Your reset session expired. Please start again.")

        salt = db.new_salt()
        c.execute(
            "UPDATE users SET password_hash=?, salt=? WHERE id=?",
            (db.hash_password(body.new_password, salt), salt, user["id"]),
        )
        c.execute("UPDATE password_resets SET token_used=1 WHERE user_id=?", (user["id"],))
        # sign out every phone that was logged in with the old password
        c.execute("DELETE FROM sessions WHERE user_id=?", (user["id"],))
    return {"ok": True}

# ---------------- results history ----------------
# Each result carries the FINAL score in "accuracy" (the teacher's score once reviewed,
# otherwise the system's), the system's original in "ai_accuracy", and the review info.
@app.get("/results")
def my_results(authorization: Optional[str] = Header(None)):
    row = user_from_header(authorization)
    if not row:
        raise HTTPException(401, "Not logged in.")
    with db.conn() as c:
        rows = c.execute(
            RESULT_SELECT + "WHERE r.user_id=? ORDER BY r.id DESC",
            (row["id"],),
        ).fetchall()
    return [result_row_json(r) for r in rows]


@app.delete("/results")
def clear_results(authorization: Optional[str] = Header(None)):
    """Deletes ONLY the logged-in user's saved results."""
    row = user_from_header(authorization)
    if not row:
        raise HTTPException(401, "Not logged in.")
    with db.conn() as c:
        cur = c.execute("DELETE FROM results WHERE user_id=?", (row["id"],))
    return {"deleted": cur.rowcount}


# ---------------- teacher: see every learner's results ----------------
def require_teacher(authorization: Optional[str]):
    row, _ = require_user(authorization)
    if row["role"] != "teacher":
        raise HTTPException(403, "Only teachers can see this.")
    return row


# Adds POST /teacher/results/{id}/review (teachers only)
register_review(app, require_teacher)


@app.get("/teacher/students")
def teacher_students(authorization: Optional[str] = Header(None)):
    """Every learner with a short summary of their results."""
    require_teacher(authorization)
    with db.conn() as c:
        students = c.execute(
            "SELECT id, first_name, last_name, email, avatar, section FROM users WHERE role='learner' "
            "ORDER BY lower(last_name), lower(first_name)"
        ).fetchall()
        rows = c.execute(
            "SELECT user_id, passage_id, COALESCE(final_accuracy, accuracy) AS accuracy, "
            "review_status, created_at FROM results ORDER BY id DESC"
        ).fetchall()

    # newest result of each passage, per learner (rows are newest first)
    latest = {}
    last_seen = {}
    to_review = {}
    for r in rows:
        key = (r["user_id"], r["passage_id"])
        if key not in latest:
            latest[key] = r["accuracy"]
            if (r["review_status"] or "pending") == "pending":
                to_review[r["user_id"]] = to_review.get(r["user_id"], 0) + 1
        last_seen.setdefault(r["user_id"], r["created_at"])

    out = []
    for st in students:
        accs = [a for (uid, _), a in latest.items() if uid == st["id"]]
        out.append(
            {
                "id": st["id"],
                "firstName": st["first_name"],
                "lastName": st["last_name"],
                "email": st["email"],
                "section": st["section"] or "",
                "avatarUrl": avatar_url(st["id"], st["avatar"]),
                "passagesDone": len(accs),
                "average": (sum(accs) / len(accs)) if accs else None,
                "lastAt": last_seen.get(st["id"]),
                "pendingReview": to_review.get(st["id"], 0),
            }
        )
    return out


class SectionBody(BaseModel):
    section: str


@app.post("/teacher/students/{student_id}/section")
def teacher_set_section(student_id: int, body: SectionBody, authorization: Optional[str] = Header(None)):
    """A teacher changes a learner's section."""
    require_teacher(authorization)
    section = clean_section(body.section)
    if not section:
        raise HTTPException(400, "Please enter a section.")
    with db.conn() as c:
        cur = c.execute("UPDATE users SET section=? WHERE id=? AND role='learner'", (section, student_id))
        if cur.rowcount == 0:
            raise HTTPException(404, "Learner not found.")
    return {"id": student_id, "section": section}


@app.get("/teacher/students/{student_id}/results")
def teacher_student_results(student_id: int, authorization: Optional[str] = Header(None)):
    """All saved results of one learner (newest first), same shape as /results."""
    require_teacher(authorization)
    with db.conn() as c:
        st = c.execute(
            "SELECT id FROM users WHERE id=? AND role='learner'", (student_id,)
        ).fetchone()
        if not st:
            raise HTTPException(404, "Learner not found.")
        rows = c.execute(
            RESULT_SELECT + "WHERE r.user_id=? ORDER BY r.id DESC",
            (student_id,),
        ).fetchall()
    return [result_row_json(r) for r in rows]


# ---------------- existing routes ----------------
@app.get("/")
def root():
    return {"status": "CAMPAS server running"}


# ---------------- evaluation time log ----------------
# Every video that is evaluated adds one line to evaluation_log.csv (next to main.py):
#   video_seconds        = length of the uploaded video
#   recognition_seconds  = time the sign recognizer needed
#   comparison_seconds   = time to compare with the passage and score it
#   total_seconds        = recognition + comparison (server processing time, without the upload)
# Open the file in Excel (close it again before the next evaluation, Windows locks open files).
EVAL_LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "evaluation_log.csv")
EVAL_LOG_FIELDS = [
    "logged_at", "user_id", "passage_id", "video_seconds",
    "recognition_seconds", "comparison_seconds", "total_seconds", "accuracy",
]
_eval_log_lock = threading.Lock()
# Only one video is evaluated at a time (the recognizer is heavy). Other requests
# (login, other uploads) are NOT blocked while a video is being checked.
_assess_lock = threading.Lock()


def video_seconds(path):
    """Length of a video in seconds (None if it can't be read)."""
    try:
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        cap.release()
        return round(frames / fps, 2) if fps > 0 and frames > 0 else None
    except Exception:
        return None


def log_evaluation(user, passage_id, timing, accuracy):
    """Adds one line to evaluation_log.csv. A logging problem never stops the assessment."""
    try:
        with _eval_log_lock:
            is_new = not os.path.exists(EVAL_LOG_PATH)
            with open(EVAL_LOG_PATH, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if is_new:
                    w.writerow(EVAL_LOG_FIELDS)
                w.writerow([
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    user["id"] if user else "",
                    passage_id,
                    timing["video_seconds"] if timing["video_seconds"] is not None else "",
                    timing["recognition_seconds"],
                    timing["comparison_seconds"],
                    timing["total_seconds"],
                    round(float(accuracy), 2) if accuracy is not None else "",
                ])
    except Exception as e:
        print("Could not write evaluation log:", e, flush=True)


def _evaluate_one(user, path, pid):
    """Checks ONE saved video and returns its result (with the timing). One video at a time."""
    vid_len = video_seconds(path)
    t_wait = time.perf_counter()
    with _assess_lock:                                       # one video at a time, the others wait
        waited = round(time.perf_counter() - t_wait, 2)
        t0 = time.perf_counter()
        recognized = recognize_fsl(path)                     # [{"word": "...", "confidence": 0.9}, ...]
        t1 = time.perf_counter()
        print(f"Passage {pid}: {recognized}", flush=True)
        print("PASSAGE TEXT:", PASSAGES.get(pid), flush=True)
        res = compare_passage(pid, PASSAGES[pid], recognized, GLOSSES.get(pid))
        t2 = time.perf_counter()
    timing = {
        "waited_seconds": waited,
        "video_seconds": vid_len,
        "recognition_seconds": round(t1 - t0, 2),
        "comparison_seconds": round(t2 - t1, 2),
        "total_seconds": round(t2 - t0, 2),
    }
    res["timing"] = timing                                   # also saved with the result
    print(
        f"[TIMING] passage {pid}: waited {waited}s | video {vid_len}s | recognition {timing['recognition_seconds']}s | "
        f"comparison {timing['comparison_seconds']}s | total {timing['total_seconds']}s",
        flush=True,
    )
    log_evaluation(user, pid, timing, res.get("accuracy"))
    return res


def _overall(results):
    return sum(r["accuracy"] for r in results) / len(results) if results else 0.0


def _save_results(user, results):
    """Saves the results to the database for logged-in users."""
    if not user:
        return
    with db.conn() as c:
        for r in results:
            c.execute(
                "INSERT INTO results (user_id, passage_id, accuracy, result_json) VALUES (?,?,?,?)",
                (user["id"], r["passage_id"], r["accuracy"], json.dumps(r)),
            )


# ---- Old route: uploads and waits for the result in ONE request (kept for compatibility) ----
@app.post("/assess")
def assess(
    videos: List[UploadFile] = File(...),
    passage_ids: List[int] = Form(...),
    authorization: Optional[str] = Header(None),
):
    user = user_from_header(authorization)   # None if not logged in (still works)
    results = []
    for video, pid in zip(videos, passage_ids):
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        try:
            shutil.copyfileobj(video.file, tmp); tmp.close()
            results.append(_evaluate_one(user, tmp.name, pid))
        finally:
            os.remove(tmp.name)                                   # privacy: delete uploads
    _save_results(user, results)
    return {"overall_accuracy": _overall(results), "passages": results}


# ---- New routes used by the app: upload returns at once, the check runs in the background ----
# The app then asks /assess/status/<job_id> every few seconds. No request ever stays open for
# minutes, so the tunnel can not cut the connection during a long check.
# Jobs live in memory: if the server restarts during a check, the app is told to submit again.
_jobs = {}                      # job_id -> {"user_id", "status", "result", "error", "created"}
_jobs_lock = threading.Lock()
JOB_KEEP_SECONDS = 60 * 60      # finished jobs are forgotten after an hour


def _run_job(job_id, user, items):
    try:
        results = [_evaluate_one(user, path, pid) for path, pid in items]
        _save_results(user, results)
        out = {"overall_accuracy": _overall(results), "passages": results}
        with _jobs_lock:
            _jobs[job_id].update(status="done", result=out)
    except Exception as e:
        print("Assessment failed:", repr(e), flush=True)
        with _jobs_lock:
            _jobs[job_id].update(status="error", error="The system could not check this video. Please try again.")
    finally:
        for path, _ in items:
            try:
                os.remove(path)                                   # privacy: delete uploads
            except OSError:
                pass


@app.post("/assess/start")
def assess_start(
    videos: List[UploadFile] = File(...),
    passage_ids: List[int] = Form(...),
    authorization: Optional[str] = Header(None),
):
    user = user_from_header(authorization)
    if len(videos) != len(passage_ids):
        raise HTTPException(400, "Every video needs a passage number.")
    for pid in passage_ids:
        if pid not in PASSAGES:
            raise HTTPException(400, f"Unknown passage {pid}.")

    items = []
    try:
        for video, pid in zip(videos, passage_ids):
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            items.append((tmp.name, pid))
            try:
                shutil.copyfileobj(video.file, tmp)
            finally:
                tmp.close()
    except Exception:
        for path, _ in items:
            try:
                os.remove(path)
            except OSError:
                pass
        raise HTTPException(500, "The upload failed. Please try again.")

    job_id = secrets.token_urlsafe(16)
    now = time.time()
    with _jobs_lock:
        for jid in [j for j, v in _jobs.items() if v["status"] != "working" and now - v["created"] > JOB_KEEP_SECONDS]:
            del _jobs[jid]
        _jobs[job_id] = {
            "user_id": user["id"] if user else None,
            "status": "working",
            "result": None,
            "error": None,
            "created": now,
        }
    threading.Thread(target=_run_job, args=(job_id, user, items), daemon=True).start()
    return {"job_id": job_id}


@app.get("/assess/status/{job_id}")
def assess_status(job_id: str, authorization: Optional[str] = Header(None)):
    user = user_from_header(authorization)
    with _jobs_lock:
        job = _jobs.get(job_id)
        mine = job is not None and job["user_id"] == (user["id"] if user else None)
        snapshot = dict(job) if mine else None
    if not snapshot:
        raise HTTPException(404, "That check is no longer available. Please submit again.")
    out = {"status": snapshot["status"]}
    if snapshot["status"] == "done":
        out["result"] = snapshot["result"]
    elif snapshot["status"] == "error":
        out["error"] = snapshot["error"]
    return out