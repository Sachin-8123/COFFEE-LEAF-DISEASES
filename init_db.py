import sqlite3
from hashlib import sha256

def hash_password(password):
    """Hashes a password using SHA256."""
    return sha256(password.encode()).hexdigest()

# Connect to the database
conn = sqlite3.connect('vitamin.db')
cursor = conn.cursor()

# Create the user table if it doesn't exist
cursor.execute('''
CREATE TABLE IF NOT EXISTS user (
    u_id INTEGER PRIMARY KEY AUTOINCREMENT,
    uname TEXT NOT NULL,
    email TEXT NOT NULL UNIQUE,
    password TEXT NOT NULL
)
''')

# Insert sample users
sample_users = [
    ('test', 'test@gmail.com', hash_password('test')),
    ('test-user', 'test-user@gmail.com', hash_password('test')),
    ('Zamiya mariyamma', 'zam@gmail.com', hash_password('test')),
    ('Zamiya mariyamma', 'zami@gmail.com', hash_password('test'))
]

for user in sample_users:
    try:
        cursor.execute("INSERT INTO user (uname, email, password) VALUES (?, ?, ?)", user)
        print(f"Inserted user: {user[0]}")
    except sqlite3.IntegrityError:
        print(f"User with email {user[1]} already exists")

conn.commit()
conn.close()
print("Database initialized with sample users")