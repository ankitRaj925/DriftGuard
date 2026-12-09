import os

from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./driftguard.db")
MODEL_PATH = os.getenv("MODEL_PATH", "models_store/model.pkl")
MODEL_VERSION = os.getenv("MODEL_VERSION", "v1")

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

CHECK_INTERVAL_MINUTES = int(os.getenv("CHECK_INTERVAL_MINUTES", "15"))
WINDOW_SIZE = int(os.getenv("WINDOW_SIZE", "200"))
MIN_ROWS = int(os.getenv("MIN_ROWS", "100"))
ALERT_COOLDOWN_MINUTES = int(os.getenv("ALERT_COOLDOWN_MINUTES", "60"))