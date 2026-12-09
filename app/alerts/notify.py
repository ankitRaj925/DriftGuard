import requests

from app.config import TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID


def send_alert(message: str) -> bool:
    """Always prints to the console; also sends to Telegram if configured."""
    print(f"[ALERT] {message}")

    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("[ALERT] Telegram is not configured, console output only.")
        return False

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    try:
        r = requests.post(
            url, json={"chat_id": TELEGRAM_CHAT_ID, "text": message}, timeout=10
        )
        if not r.ok:
            # Never print the URL, it contains the bot token
            reason = r.json().get("description", r.text)
            print(f"[ALERT] Telegram error {r.status_code}: {reason}")
            return False
        return True
    except requests.RequestException as e:
        print(f"[ALERT] Telegram network error: {type(e).__name__}")
        return False