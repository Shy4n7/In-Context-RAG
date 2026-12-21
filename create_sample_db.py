"""Create profice.db, a small SQLite database with invented data for trying the API locally."""

import datetime
import os
import sqlite3

DB_FILE = "profice.db"


def days_ago(days: int) -> str:
    return (datetime.date.today() - datetime.timedelta(days=days)).isoformat()


def main():
    if os.path.exists(DB_FILE):
        raise SystemExit(f"{DB_FILE} already exists. Delete it first to rebuild the sample data.")

    conn = sqlite3.connect(DB_FILE)
    conn.executescript(
        """
        CREATE TABLE trainers (id INTEGER PRIMARY KEY, name TEXT);
        CREATE TABLE courses (id INTEGER PRIMARY KEY, title TEXT);
        CREATE TABLE batches (id INTEGER PRIMARY KEY, batch_code TEXT);
        CREATE TABLE upload_sessions (id INTEGER PRIMARY KEY, filename TEXT);
        CREATE TABLE feedback_records (
            id INTEGER PRIMARY KEY,
            created_at TEXT,
            student_name TEXT,
            feedback_text TEXT,
            rating REAL,
            department TEXT,
            trainer_id INTEGER REFERENCES trainers(id),
            upload_session_id INTEGER REFERENCES upload_sessions(id)
        );
        """
    )
    conn.executemany("INSERT INTO trainers VALUES (?, ?)", [
        (1, "Priya Sharma"), (2, "Dr. Arjun Rao"), (3, "Arjun D"),
    ])
    conn.executemany("INSERT INTO courses VALUES (?, ?)", [
        (1, "Intro to Python"), (2, "Cloud Basics"),
    ])
    conn.executemany("INSERT INTO batches VALUES (?, ?)", [(1, "CS-A"), (2, "IT-B")])
    conn.execute("INSERT INTO upload_sessions VALUES (1, 'sample_feedback.xlsx')")
    conn.executemany("INSERT INTO feedback_records VALUES (?, ?, ?, ?, ?, ?, ?, ?)", [
        (1, days_ago(5), "Student A", "Explains concepts clearly", 5, "CS", 1, 1),
        (2, days_ago(12), "Student B", "Good examples, a little fast", 4, "CS", 1, 1),
        (3, days_ago(20), "Student C", "Moves too quickly through labs", 3, "IT", 2, 1),
        (4, days_ago(33), "Student D", "Very engaging sessions", 5, "Cloud", 3, 1),
        (5, days_ago(140), "Student E", "Slides were hard to follow", 2, "IT", 2, 1),
    ])
    conn.commit()
    conn.close()
    print(f"Created {DB_FILE} with sample data.")


if __name__ == "__main__":
    main()
