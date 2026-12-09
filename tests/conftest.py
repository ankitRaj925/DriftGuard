import os

# Must be set before the app is imported, so tests never touch the real DB or Telegram
os.environ["DATABASE_URL"] = "sqlite:///./test_driftguard.db"
os.environ["TELEGRAM_BOT_TOKEN"] = ""
os.environ["TELEGRAM_CHAT_ID"] = ""