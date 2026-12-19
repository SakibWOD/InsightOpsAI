import os
from sqlalchemy import create_engine

# বর্তমানে যেখানে database.py ফাইলটি আছে, তার সঠিক ডিরেক্টরি বের করা
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ডাইনামিকভাবে Database ফোল্ডার ও insightops.db ফাইলের পাথ তৈরি করা
DB_PATH = os.path.abspath(os.path.join(BASE_DIR, "..", "Database", "insightops.db"))
DATABASE_URL = f"sqlite:///{DB_PATH}"

print(f"Connecting to database at: {DB_PATH}") # চেক করার জন্য টার্মিনালে পাথ প্রিন্ট করবে

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False}
)