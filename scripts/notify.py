"""Send an email when a run ends, with the settings of `notify.toml`.

Check your settings before a long run:

    uv run python scripts/notify.py
"""

import os
import smtplib
import socket
import ssl
import sys
import tomllib
from email.message import EmailMessage
from pathlib import Path

import certifi

SETTINGS = Path(__file__).resolve().parent.parent / "notify.toml"


def load_settings():
    """Read `notify.toml`, and explain what to do if it is missing or incomplete."""
    if not SETTINGS.exists():
        raise SystemExit("notify.toml not found: copy notify.example.toml to notify.toml and fill it in")
    settings = tomllib.loads(SETTINGS.read_text(encoding="utf-8"))
    missing = [k for k in ("host", "port", "user", "password", "to") if not settings.get(k)]
    if missing:
        raise SystemExit("notify.toml: please fill in " + ", ".join(missing))
    if os.name == "posix" and SETTINGS.stat().st_mode & 0o077:
        print("Warning: other users of this machine can read notify.toml. Run: chmod 600 notify.toml")
    return settings


def _connect(settings):
    context = ssl.create_default_context()
    context.load_verify_locations(certifi.where())
    if settings["port"] == 465:  # encrypted from the start
        server = smtplib.SMTP_SSL(settings["host"], 465, timeout=30, context=context)
    else:  # usually 587: encryption is switched on before the password is sent
        server = smtplib.SMTP(settings["host"], settings["port"], timeout=30)
        server.starttls(context=context)
    server.login(settings["user"], settings["password"])
    return server


def check():
    """Log in to the mail server without sending anything. Stops the script if it fails."""
    try:
        with _connect(load_settings()):
            pass
    except (OSError, smtplib.SMTPException) as error:
        raise SystemExit(f"Cannot log in to the mail server: {error}") from None


def send(subject, body):
    """Send an email. A mail problem is printed, never raised, so it cannot harm a run."""
    try:
        settings = load_settings()
        message = EmailMessage()
        message["Subject"] = subject
        message["From"] = settings["user"]
        message["To"] = settings["to"]
        message.set_content(f"{body}\n\nMachine: {socket.gethostname()}\n")
        with _connect(settings) as server:
            server.send_message(message)
        return True
    except (Exception, SystemExit) as error:
        print(f"The email could not be sent: {error}")
        return False


if __name__ == "__main__":
    sent = send("KpMS test email", "If you can read this, the scripts can email you.")
    print("Test email sent. Check your inbox and your spam folder." if sent else "Test failed.")
    sys.exit(0 if sent else 1)
