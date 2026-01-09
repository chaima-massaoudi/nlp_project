"""
Azure Blob Storage Integration for Emotion Analytics
=====================================================
Stores emotion predictions and analytics in Azure Blob Storage.

Environment Variables Required:
  - AZURE_STORAGE_CONNECTION_STRING: Azure Storage connection string
  OR
  - AZURE_STORAGE_ACCOUNT_NAME: Storage account name
  - AZURE_STORAGE_ACCOUNT_KEY: Storage account key

Optional:
  - AZURE_STORAGE_CONTAINER: Container name (default: emotion-analytics)
"""

import os
import json
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
from functools import lru_cache
import uuid

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Try to import Azure Storage SDK
try:
    from azure.storage.blob import BlobServiceClient, ContainerClient
    AZURE_STORAGE_AVAILABLE = True
except ImportError:
    AZURE_STORAGE_AVAILABLE = False
    logger.warning("Azure Storage SDK not installed. Run: pip install azure-storage-blob")


class AzureBlobLogger:
    """
    Azure Blob Storage logger for emotion analytics.
    Stores predictions, sessions, and analytics data.
    """
    
    def __init__(self, container_name: str = None):
        """Initialize Azure Blob Storage client."""
        self.container_name = container_name or os.getenv('AZURE_STORAGE_CONTAINER', 'emotion-analytics')
        self.blob_service_client = None
        self.container_client = None
        self.is_connected = False
        
        self._initialize_client()
    
    def _initialize_client(self) -> None:
        """Initialize Azure Blob Storage client."""
        if not AZURE_STORAGE_AVAILABLE:
            logger.warning("Azure Storage SDK not available. Logging disabled.")
            return
        
        # Try connection string first
        connection_string = os.getenv('AZURE_STORAGE_CONNECTION_STRING')
        
        if connection_string:
            try:
                self.blob_service_client = BlobServiceClient.from_connection_string(connection_string)
                self._ensure_container_exists()
                self.is_connected = True
                logger.info(f"✓ Azure Blob Storage connected: {self.container_name}")
                return
            except Exception as e:
                logger.error(f"Failed to connect with connection string: {e}")
        
        # Try account name + key
        account_name = os.getenv('AZURE_STORAGE_ACCOUNT_NAME')
        account_key = os.getenv('AZURE_STORAGE_ACCOUNT_KEY')
        
        if account_name and account_key:
            try:
                account_url = f"https://{account_name}.blob.core.windows.net"
                self.blob_service_client = BlobServiceClient(
                    account_url=account_url,
                    credential=account_key
                )
                self._ensure_container_exists()
                self.is_connected = True
                logger.info(f"✓ Azure Blob Storage connected: {self.container_name}")
                return
            except Exception as e:
                logger.error(f"Failed to connect with account credentials: {e}")
        
        logger.warning(
            "Azure Storage credentials not found. "
            "Set AZURE_STORAGE_CONNECTION_STRING or AZURE_STORAGE_ACCOUNT_NAME + AZURE_STORAGE_ACCOUNT_KEY. "
            "Logging disabled."
        )
    
    def _ensure_container_exists(self) -> None:
        """Ensure the container exists, create if not."""
        try:
            self.container_client = self.blob_service_client.get_container_client(self.container_name)
            if not self.container_client.exists():
                self.container_client.create_container()
                logger.info(f"Created container: {self.container_name}")
        except Exception as e:
            logger.error(f"Error ensuring container exists: {e}")
            raise
    
    def _get_blob_path(self, category: str, date: datetime = None) -> str:
        """Generate blob path with date partitioning."""
        date = date or datetime.utcnow()
        return f"{category}/{date.year}/{date.month:02d}/{date.day:02d}"
    
    def log_prediction(
        self,
        user_text: str,
        predicted_emotion: str,
        confidence: float,
        all_probabilities: Dict[str, float],
        response: str = None,
        response_source: str = "azure_openai",
        session_id: str = None
    ) -> Optional[str]:
        """
        Log an emotion prediction to Azure Blob Storage.
        
        Returns:
            Prediction ID if successful, None otherwise
        """
        if not self.is_connected:
            return None
        
        prediction_id = str(uuid.uuid4())
        timestamp = datetime.utcnow()
        
        prediction_data = {
            "id": prediction_id,
            "timestamp": timestamp.isoformat(),
            "session_id": session_id,
            "user_text": user_text,
            "predicted_emotion": predicted_emotion,
            "confidence": confidence,
            "all_probabilities": all_probabilities,
            "response": response,
            "response_source": response_source
        }
        
        try:
            blob_path = f"{self._get_blob_path('predictions', timestamp)}/{prediction_id}.json"
            blob_client = self.container_client.get_blob_client(blob_path)
            blob_client.upload_blob(json.dumps(prediction_data, indent=2), overwrite=True)
            logger.debug(f"Logged prediction: {prediction_id}")
            return prediction_id
        except Exception as e:
            logger.error(f"Failed to log prediction: {e}")
            return None
    
    def log_session(
        self,
        session_id: str,
        start_time: datetime,
        end_time: datetime = None,
        message_count: int = 0,
        emotion_distribution: Dict[str, int] = None
    ) -> bool:
        """Log session data to Azure Blob Storage."""
        if not self.is_connected:
            return False
        
        session_data = {
            "session_id": session_id,
            "start_time": start_time.isoformat(),
            "end_time": end_time.isoformat() if end_time else None,
            "message_count": message_count,
            "emotion_distribution": emotion_distribution or {},
            "logged_at": datetime.utcnow().isoformat()
        }
        
        try:
            blob_path = f"{self._get_blob_path('sessions', start_time)}/{session_id}.json"
            blob_client = self.container_client.get_blob_client(blob_path)
            blob_client.upload_blob(json.dumps(session_data, indent=2), overwrite=True)
            logger.debug(f"Logged session: {session_id}")
            return True
        except Exception as e:
            logger.error(f"Failed to log session: {e}")
            return False
    
    def get_predictions(
        self,
        start_date: datetime = None,
        end_date: datetime = None,
        limit: int = 100
    ) -> List[Dict[str, Any]]:
        """
        Get predictions from Azure Blob Storage.
        
        Args:
            start_date: Start date for filtering (default: last 7 days)
            end_date: End date for filtering (default: now)
            limit: Maximum number of predictions to return
        
        Returns:
            List of prediction dictionaries
        """
        if not self.is_connected:
            return []
        
        end_date = end_date or datetime.utcnow()
        start_date = start_date or (end_date - timedelta(days=7))
        
        predictions = []
        
        try:
            # List blobs in the predictions folder
            blobs = self.container_client.list_blobs(name_starts_with="predictions/")
            
            for blob in blobs:
                if len(predictions) >= limit:
                    break
                
                try:
                    blob_client = self.container_client.get_blob_client(blob.name)
                    content = blob_client.download_blob().readall()
                    prediction = json.loads(content)
                    
                    # Filter by date
                    pred_time = datetime.fromisoformat(prediction['timestamp'])
                    if start_date <= pred_time <= end_date:
                        predictions.append(prediction)
                except Exception as e:
                    logger.warning(f"Failed to read blob {blob.name}: {e}")
            
            # Sort by timestamp descending
            predictions.sort(key=lambda x: x['timestamp'], reverse=True)
            return predictions[:limit]
            
        except Exception as e:
            logger.error(f"Failed to get predictions: {e}")
            return []
    
    def get_analytics_summary(self, days: int = 7) -> Dict[str, Any]:
        """
        Get analytics summary for the last N days.
        
        Returns:
            Dictionary with analytics metrics
        """
        end_date = datetime.utcnow()
        start_date = end_date - timedelta(days=days)
        
        predictions = self.get_predictions(start_date, end_date, limit=1000)
        
        if not predictions:
            return {
                "total_predictions": 0,
                "emotion_distribution": {},
                "avg_confidence": 0,
                "by_date": {},
                "period_days": days
            }
        
        # Calculate metrics
        emotion_counts = {}
        confidence_sum = 0
        by_date = {}
        
        for pred in predictions:
            emotion = pred.get('predicted_emotion', 'unknown')
            emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1
            confidence_sum += pred.get('confidence', 0)
            
            # Group by date
            date_str = pred['timestamp'][:10]
            if date_str not in by_date:
                by_date[date_str] = {"count": 0, "emotions": {}}
            by_date[date_str]["count"] += 1
            by_date[date_str]["emotions"][emotion] = by_date[date_str]["emotions"].get(emotion, 0) + 1
        
        return {
            "total_predictions": len(predictions),
            "emotion_distribution": emotion_counts,
            "avg_confidence": confidence_sum / len(predictions) if predictions else 0,
            "by_date": by_date,
            "period_days": days
        }


class LocalFallbackLogger:
    """
    Local file-based fallback logger when Azure Storage is not available.
    Stores data in JSON files locally.
    """
    
    def __init__(self, log_dir: str = "logs"):
        """Initialize local logger."""
        self.log_dir = log_dir
        self.predictions_file = os.path.join(log_dir, "predictions.json")
        self.sessions_file = os.path.join(log_dir, "sessions.json")
        self.is_connected = True  # Local is always available
        
        self._ensure_log_dir()
    
    def _ensure_log_dir(self) -> None:
        """Ensure log directory exists."""
        os.makedirs(self.log_dir, exist_ok=True)
    
    def _read_json_file(self, filepath: str) -> List[Dict]:
        """Read JSON file, return empty list if not exists."""
        try:
            if os.path.exists(filepath):
                with open(filepath, 'r') as f:
                    return json.load(f)
        except Exception as e:
            logger.warning(f"Failed to read {filepath}: {e}")
        return []
    
    def _write_json_file(self, filepath: str, data: List[Dict]) -> bool:
        """Write data to JSON file."""
        try:
            with open(filepath, 'w') as f:
                json.dump(data, f, indent=2, default=str)
            return True
        except Exception as e:
            logger.error(f"Failed to write {filepath}: {e}")
            return False
    
    def log_prediction(
        self,
        user_text: str,
        predicted_emotion: str,
        confidence: float,
        all_probabilities: Dict[str, float],
        response: str = None,
        response_source: str = "template",
        session_id: str = None
    ) -> Optional[str]:
        """Log prediction to local file."""
        prediction_id = str(uuid.uuid4())
        
        prediction_data = {
            "id": prediction_id,
            "timestamp": datetime.utcnow().isoformat(),
            "session_id": session_id,
            "user_text": user_text,
            "predicted_emotion": predicted_emotion,
            "confidence": confidence,
            "all_probabilities": all_probabilities,
            "response": response,
            "response_source": response_source
        }
        
        predictions = self._read_json_file(self.predictions_file)
        predictions.append(prediction_data)
        
        # Keep only last 1000 predictions
        if len(predictions) > 1000:
            predictions = predictions[-1000:]
        
        if self._write_json_file(self.predictions_file, predictions):
            return prediction_id
        return None
    
    def log_session(
        self,
        session_id: str,
        start_time: datetime,
        end_time: datetime = None,
        message_count: int = 0,
        emotion_distribution: Dict[str, int] = None
    ) -> bool:
        """Log session to local file."""
        session_data = {
            "session_id": session_id,
            "start_time": start_time.isoformat(),
            "end_time": end_time.isoformat() if end_time else None,
            "message_count": message_count,
            "emotion_distribution": emotion_distribution or {}
        }
        
        sessions = self._read_json_file(self.sessions_file)
        
        # Update existing or add new
        updated = False
        for i, s in enumerate(sessions):
            if s.get('session_id') == session_id:
                sessions[i] = session_data
                updated = True
                break
        
        if not updated:
            sessions.append(session_data)
        
        return self._write_json_file(self.sessions_file, sessions)
    
    def get_predictions(
        self,
        start_date: datetime = None,
        end_date: datetime = None,
        limit: int = 100
    ) -> List[Dict[str, Any]]:
        """Get predictions from local file."""
        predictions = self._read_json_file(self.predictions_file)
        
        if start_date or end_date:
            end_date = end_date or datetime.utcnow()
            start_date = start_date or (end_date - timedelta(days=365))
            
            filtered = []
            for pred in predictions:
                try:
                    pred_time = datetime.fromisoformat(pred['timestamp'])
                    if start_date <= pred_time <= end_date:
                        filtered.append(pred)
                except:
                    pass
            predictions = filtered
        
        # Sort by timestamp descending
        predictions.sort(key=lambda x: x.get('timestamp', ''), reverse=True)
        return predictions[:limit]
    
    def get_analytics_summary(self, days: int = 7) -> Dict[str, Any]:
        """Get analytics summary from local data."""
        end_date = datetime.utcnow()
        start_date = end_date - timedelta(days=days)
        
        predictions = self.get_predictions(start_date, end_date, limit=1000)
        
        if not predictions:
            return {
                "total_predictions": 0,
                "emotion_distribution": {},
                "avg_confidence": 0,
                "by_date": {},
                "period_days": days
            }
        
        emotion_counts = {}
        confidence_sum = 0
        by_date = {}
        
        for pred in predictions:
            emotion = pred.get('predicted_emotion', 'unknown')
            emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1
            confidence_sum += pred.get('confidence', 0)
            
            date_str = pred['timestamp'][:10]
            if date_str not in by_date:
                by_date[date_str] = {"count": 0, "emotions": {}}
            by_date[date_str]["count"] += 1
            by_date[date_str]["emotions"][emotion] = by_date[date_str]["emotions"].get(emotion, 0) + 1
        
        return {
            "total_predictions": len(predictions),
            "emotion_distribution": emotion_counts,
            "avg_confidence": confidence_sum / len(predictions) if predictions else 0,
            "by_date": by_date,
            "period_days": days
        }


def get_analytics_logger() -> 'AzureBlobLogger | LocalFallbackLogger':
    """
    Get the appropriate analytics logger.
    Returns Azure Blob logger if configured, otherwise local fallback.
    """
    azure_logger = AzureBlobLogger()
    if azure_logger.is_connected:
        return azure_logger
    
    logger.info("Using local file-based logging as fallback")
    return LocalFallbackLogger()


def check_storage_status() -> Dict[str, Any]:
    """Check Azure Storage configuration status."""
    return {
        'sdk_installed': AZURE_STORAGE_AVAILABLE,
        'connection_string_set': bool(os.getenv('AZURE_STORAGE_CONNECTION_STRING')),
        'account_name_set': bool(os.getenv('AZURE_STORAGE_ACCOUNT_NAME')),
        'account_key_set': bool(os.getenv('AZURE_STORAGE_ACCOUNT_KEY')),
        'container_name': os.getenv('AZURE_STORAGE_CONTAINER', 'emotion-analytics')
    }


if __name__ == "__main__":
    # Test the integration
    print("Testing Azure Blob Storage Integration...")
    
    status = check_storage_status()
    print(f"\nConfiguration Status:")
    for key, value in status.items():
        print(f"  {key}: {value}")
    
    logger_instance = get_analytics_logger()
    print(f"\nLogger Type: {type(logger_instance).__name__}")
    print(f"Connected: {logger_instance.is_connected}")
    
    # Test logging
    pred_id = logger_instance.log_prediction(
        user_text="I'm feeling happy today!",
        predicted_emotion="joy",
        confidence=0.92,
        all_probabilities={"joy": 0.92, "surprise": 0.05, "neutral": 0.03},
        response="That's wonderful!",
        response_source="azure_openai"
    )
    print(f"\nTest prediction logged: {pred_id}")
