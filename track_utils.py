"""
Tracking Utilities for Emotion Chatbot
Provides database storage for monitoring and analytics
"""
import sqlite3
import os
from datetime import datetime
from typing import List, Dict, Optional, Tuple
import json

DATABASE_PATH = 'chatbot_data.db'


def get_connection():
    """Get database connection."""
    conn = sqlite3.connect(DATABASE_PATH)
    return conn


def init_database():
    """Initialize the database with required tables."""
    conn = get_connection()
    c = conn.cursor()
    
    # Table for page/section visits
    c.execute('''
        CREATE TABLE IF NOT EXISTS page_visits (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            page_name TEXT NOT NULL,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # Table for emotion predictions
    c.execute('''
        CREATE TABLE IF NOT EXISTS emotion_predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_text TEXT NOT NULL,
            predicted_emotion TEXT NOT NULL,
            confidence REAL,
            all_probabilities TEXT,
            response TEXT,
            response_source TEXT,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # Table for conversation sessions
    c.execute('''
        CREATE TABLE IF NOT EXISTS sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT UNIQUE NOT NULL,
            start_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            end_time TIMESTAMP,
            message_count INTEGER DEFAULT 0,
            dominant_emotion TEXT
        )
    ''')
    
    # Table for feedback (optional user ratings)
    c.execute('''
        CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            prediction_id INTEGER,
            rating INTEGER,
            correct_emotion TEXT,
            comment TEXT,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (prediction_id) REFERENCES emotion_predictions(id)
        )
    ''')
    
    conn.commit()
    conn.close()
    

# Page Visit Tracking
def add_page_visit(page_name: str):
    """Record a page visit."""
    conn = get_connection()
    c = conn.cursor()
    c.execute(
        'INSERT INTO page_visits (page_name, timestamp) VALUES (?, ?)',
        (page_name, datetime.now())
    )
    conn.commit()
    conn.close()


def get_page_visits() -> List[Tuple]:
    """Get all page visits."""
    conn = get_connection()
    c = conn.cursor()
    c.execute('SELECT page_name, timestamp FROM page_visits ORDER BY timestamp DESC')
    data = c.fetchall()
    conn.close()
    return data


def get_page_visit_counts() -> Dict[str, int]:
    """Get page visit counts."""
    conn = get_connection()
    c = conn.cursor()
    c.execute('''
        SELECT page_name, COUNT(*) as count 
        FROM page_visits 
        GROUP BY page_name 
        ORDER BY count DESC
    ''')
    data = c.fetchall()
    conn.close()
    return {row[0]: row[1] for row in data}


# Emotion Prediction Tracking
def add_prediction(
    user_text: str,
    predicted_emotion: str,
    confidence: float,
    all_probabilities: Dict[str, float],
    response: str = None,
    response_source: str = None
) -> int:
    """Record an emotion prediction."""
    conn = get_connection()
    c = conn.cursor()
    c.execute('''
        INSERT INTO emotion_predictions 
        (user_text, predicted_emotion, confidence, all_probabilities, response, response_source, timestamp)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    ''', (
        user_text,
        predicted_emotion,
        confidence,
        json.dumps(all_probabilities),
        response,
        response_source,
        datetime.now()
    ))
    prediction_id = c.lastrowid
    conn.commit()
    conn.close()
    return prediction_id


def get_all_predictions(limit: int = 100) -> List[Dict]:
    """Get recent predictions."""
    conn = get_connection()
    c = conn.cursor()
    c.execute('''
        SELECT id, user_text, predicted_emotion, confidence, all_probabilities, 
               response, response_source, timestamp 
        FROM emotion_predictions 
        ORDER BY timestamp DESC 
        LIMIT ?
    ''', (limit,))
    
    data = c.fetchall()
    conn.close()
    
    predictions = []
    for row in data:
        predictions.append({
            'id': row[0],
            'user_text': row[1],
            'predicted_emotion': row[2],
            'confidence': row[3],
            'all_probabilities': json.loads(row[4]) if row[4] else {},
            'response': row[5],
            'response_source': row[6],
            'timestamp': row[7]
        })
    return predictions


def get_emotion_statistics() -> Dict:
    """Get emotion prediction statistics."""
    conn = get_connection()
    c = conn.cursor()
    
    # Emotion counts
    c.execute('''
        SELECT predicted_emotion, COUNT(*) as count, AVG(confidence) as avg_conf
        FROM emotion_predictions 
        GROUP BY predicted_emotion 
        ORDER BY count DESC
    ''')
    emotion_data = c.fetchall()
    
    # Total predictions
    c.execute('SELECT COUNT(*) FROM emotion_predictions')
    total = c.fetchone()[0]
    
    # Response source breakdown
    c.execute('''
        SELECT response_source, COUNT(*) as count 
        FROM emotion_predictions 
        WHERE response_source IS NOT NULL
        GROUP BY response_source
    ''')
    source_data = c.fetchall()
    
    # Recent trend (last 24 hours)
    c.execute('''
        SELECT predicted_emotion, COUNT(*) 
        FROM emotion_predictions 
        WHERE timestamp > datetime('now', '-1 day')
        GROUP BY predicted_emotion
    ''')
    recent_data = c.fetchall()
    
    conn.close()
    
    return {
        'total_predictions': total,
        'by_emotion': {row[0]: {'count': row[1], 'avg_confidence': row[2]} for row in emotion_data},
        'by_source': {row[0]: row[1] for row in source_data},
        'recent_24h': {row[0]: row[1] for row in recent_data}
    }


# Session Tracking
def create_session(session_id: str):
    """Create a new session."""
    conn = get_connection()
    c = conn.cursor()
    c.execute('''
        INSERT OR IGNORE INTO sessions (session_id, start_time)
        VALUES (?, ?)
    ''', (session_id, datetime.now()))
    conn.commit()
    conn.close()


def update_session(session_id: str, message_count: int, dominant_emotion: str = None):
    """Update session data."""
    conn = get_connection()
    c = conn.cursor()
    c.execute('''
        UPDATE sessions 
        SET message_count = ?, dominant_emotion = ?, end_time = ?
        WHERE session_id = ?
    ''', (message_count, dominant_emotion, datetime.now(), session_id))
    conn.commit()
    conn.close()


def get_session_stats() -> Dict:
    """Get session statistics."""
    conn = get_connection()
    c = conn.cursor()
    
    c.execute('SELECT COUNT(*) FROM sessions')
    total_sessions = c.fetchone()[0]
    
    c.execute('SELECT AVG(message_count) FROM sessions WHERE message_count > 0')
    avg_messages = c.fetchone()[0] or 0
    
    c.execute('''
        SELECT dominant_emotion, COUNT(*) 
        FROM sessions 
        WHERE dominant_emotion IS NOT NULL
        GROUP BY dominant_emotion
    ''')
    emotion_sessions = c.fetchall()
    
    conn.close()
    
    return {
        'total_sessions': total_sessions,
        'avg_messages_per_session': round(avg_messages, 1),
        'sessions_by_emotion': {row[0]: row[1] for row in emotion_sessions}
    }


# Feedback
def add_feedback(prediction_id: int, rating: int = None, correct_emotion: str = None, comment: str = None):
    """Add feedback for a prediction."""
    conn = get_connection()
    c = conn.cursor()
    c.execute('''
        INSERT INTO feedback (prediction_id, rating, correct_emotion, comment, timestamp)
        VALUES (?, ?, ?, ?, ?)
    ''', (prediction_id, rating, correct_emotion, comment, datetime.now()))
    conn.commit()
    conn.close()


def get_feedback_summary() -> Dict:
    """Get feedback summary."""
    conn = get_connection()
    c = conn.cursor()
    
    c.execute('SELECT AVG(rating) FROM feedback WHERE rating IS NOT NULL')
    avg_rating = c.fetchone()[0]
    
    c.execute('''
        SELECT ep.predicted_emotion, f.correct_emotion, COUNT(*)
        FROM feedback f
        JOIN emotion_predictions ep ON f.prediction_id = ep.id
        WHERE f.correct_emotion IS NOT NULL AND f.correct_emotion != ep.predicted_emotion
        GROUP BY ep.predicted_emotion, f.correct_emotion
    ''')
    misclassifications = c.fetchall()
    
    conn.close()
    
    return {
        'average_rating': round(avg_rating, 2) if avg_rating else None,
        'misclassifications': [(row[0], row[1], row[2]) for row in misclassifications]
    }


# Utility functions
def clear_old_data(days: int = 30):
    """Clear data older than specified days."""
    conn = get_connection()
    c = conn.cursor()
    
    cutoff = f"-{days} days"
    
    c.execute(f"DELETE FROM page_visits WHERE timestamp < datetime('now', '{cutoff}')")
    c.execute(f"DELETE FROM emotion_predictions WHERE timestamp < datetime('now', '{cutoff}')")
    
    conn.commit()
    conn.close()


def export_data_to_csv(output_dir: str = 'exports'):
    """Export all data to CSV files."""
    import pandas as pd
    
    os.makedirs(output_dir, exist_ok=True)
    
    conn = get_connection()
    
    # Export predictions
    df_predictions = pd.read_sql_query('SELECT * FROM emotion_predictions', conn)
    df_predictions.to_csv(os.path.join(output_dir, 'predictions.csv'), index=False)
    
    # Export page visits
    df_visits = pd.read_sql_query('SELECT * FROM page_visits', conn)
    df_visits.to_csv(os.path.join(output_dir, 'page_visits.csv'), index=False)
    
    # Export sessions
    df_sessions = pd.read_sql_query('SELECT * FROM sessions', conn)
    df_sessions.to_csv(os.path.join(output_dir, 'sessions.csv'), index=False)
    
    conn.close()
    
    print(f"Data exported to {output_dir}/")


# Initialize database on import
init_database()


if __name__ == "__main__":
    # Test the tracking functions
    print("Testing tracking utilities...")
    
    # Add test data
    add_page_visit("Home")
    add_page_visit("Chat")
    add_page_visit("Monitor")
    
    pred_id = add_prediction(
        user_text="I'm feeling really happy today!",
        predicted_emotion="joy",
        confidence=0.95,
        all_probabilities={"joy": 0.95, "love": 0.03, "surprise": 0.02},
        response="That's wonderful!",
        response_source="template"
    )
    
    print(f"Added prediction with ID: {pred_id}")
    
    # Get stats
    stats = get_emotion_statistics()
    print(f"\nEmotion Statistics:")
    print(f"  Total predictions: {stats['total_predictions']}")
    print(f"  By emotion: {stats['by_emotion']}")
    
    page_counts = get_page_visit_counts()
    print(f"\nPage visits: {page_counts}")
    
    print("\nTracking utilities working correctly!")
