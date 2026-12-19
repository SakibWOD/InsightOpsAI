import sqlite3

# ডাটাবেজ কানেক্ট করা
conn = sqlite3.connect('../Database/insightops.db')
cursor = conn.cursor()

# টেবিলগুলোর নাম বের করা
cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
tables = cursor.fetchall()

print("Tables in Database:", [t[0] for t in tables])
conn.close()