# mailer.py  -  sends the 6-digit codes by e-mail.
#
# SETTINGS (put them in a file called  mail.env  next to this file, one per line):
#   SMTP_HOST=smtp.gmail.com
#   SMTP_PORT=587
#   SMTP_USER=yourname@gmail.com
#   SMTP_PASS=abcd efgh ijkl mnop        <- a Gmail "App password", NOT your normal password
#   SMTP_FROM=CAMPAS <yourname@gmail.com>   (optional)
#
# If SMTP_HOST is missing, the code is only printed in the uvicorn window (test mode).
import os
import smtplib
from email.message import EmailMessage

HERE = os.path.dirname(os.path.abspath(__file__))


def _load_settings_file():
    """Reads mail.env (KEY=VALUE per line). Real environment variables win."""
    path = os.path.join(HERE, "mail.env")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_settings_file()


def _send(to: str, subject: str, body: str):
    host = os.environ.get("SMTP_HOST")

    # TEST MODE: no email server configured, so print the code in the terminal.
    if not host:
        print("\n" + "=" * 50, flush=True)
        print(f"  EMAIL TO {to}", flush=True)
        print(f"  {subject}", flush=True)
        print(body, flush=True)
        print("=" * 50 + "\n", flush=True)
        return

    port = int(os.environ.get("SMTP_PORT", "587"))
    user = os.environ.get("SMTP_USER")
    password = os.environ.get("SMTP_PASS", "").replace(" ", "")  # Gmail shows it with spaces

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = os.environ.get("SMTP_FROM") or user or "no-reply@campas.local"
    msg["To"] = to
    msg.set_content(body)

    if port == 465:
        server = smtplib.SMTP_SSL(host, port, timeout=10)
    else:
        server = smtplib.SMTP(host, port, timeout=10)
        server.starttls()
    with server as s:
        if user:
            s.login(user, password)
        s.send_message(msg)


def send_signup_code(to: str, code: str):
    _send(
        to,
        "Your CAMPAS sign-up code",
        f"Welcome to CAMPAS!\n\nYour sign-up code is {code}.\n\n"
        "It expires in 10 minutes. If you didn't try to create an account, you can ignore this email.",
    )


def send_reset_code(to: str, code: str):
    _send(
        to,
        "Your CAMPAS password reset code",
        f"Your CAMPAS verification code is {code}.\n\n"
        "It expires in 10 minutes. If you didn't ask for this, you can ignore this email.",
    )
