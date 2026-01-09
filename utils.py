"""
Utility functions for Emotion Detection + Chatbot System
GoEmotions Dataset Processing and Helper Functions
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional
from sklearn.preprocessing import MultiLabelBinarizer
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer

# Define the emotion labels from GoEmotions dataset
EMOTION_LABELS = [
    "admiration", "amusement", "anger", "annoyance", "approval",
    "caring", "confusion", "curiosity", "desire", "disappointment",
    "disapproval", "disgust", "embarrassment", "excitement", "fear",
    "gratitude", "grief", "joy", "love", "nervousness",
    "optimism", "pride", "realization", "relief", "remorse",
    "sadness", "surprise", "neutral"
]

# Simplified emotions mapping (for the combined dataset - 8 emotions)
SIMPLE_EMOTION_LABELS = ["anger", "disgust", "fear", "joy", "love", "neutral", "sadness", "surprise"]

# Emotion emoji mapping
EMOTION_EMOJIS = {
    "anger": "😠",
    "disgust": "🤮",
    "fear": "😨",
    "joy": "😊",
    "love": "💕",
    "neutral": "😐",
    "sadness": "😢",
    "surprise": "😮"
}

# Empathetic response templates for each emotion - Enhanced for more human-like conversation
EMPATHETIC_RESPONSES = {
    "anger": [
        "I can really hear the frustration in what you're saying. That sounds incredibly tough to deal with.",
        "Ugh, that would make me upset too! It's totally understandable to feel this way.",
        "I get it - that's genuinely frustrating. Want to vent about it? I'm all ears.",
        "That sounds so annoying! Sometimes things just don't go the way they should.",
        "I can feel the anger in your words, and honestly? It sounds justified.",
        "Wow, I'd be frustrated too in that situation. What happened exactly?"
    ],
    "disgust": [
        "Ew, I can totally understand why that would bother you!",
        "That does sound pretty gross/unpleasant. I get why you feel that way.",
        "Yuck! Some things are just really off-putting, aren't they?",
        "I can sense the disgust in your words. That must have been unpleasant.",
        "That's definitely not okay. I understand your reaction completely.",
        "Ugh, that sounds awful! Anyone would feel disgusted by that."
    ],
    "fear": [
        "Hey, it's okay to feel scared. I'm right here with you.",
        "That does sound worrying. But you know what? You're stronger than you think.",
        "I understand that anxious feeling - it can be really overwhelming sometimes.",
        "It's completely normal to feel this way. Want to talk through what's worrying you?",
        "Fear is tough, but facing it takes courage - and you're already doing that by sharing.",
        "I hear you. Sometimes uncertainty can feel really heavy. What's on your mind?"
    ],
    "joy": [
        "Oh that's amazing! 🎉 I love hearing good news! Tell me more!",
        "Yay! Your happiness is literally making me smile right now!",
        "That's so awesome! You totally deserve this happiness!",
        "I can feel your excitement! What's making today so great?",
        "This is wonderful! Keep riding that wave of happiness!",
        "Love this energy! What happened that's got you feeling so good?"
    ],
    "love": [
        "Aww, that's so sweet! Love is such a beautiful thing.",
        "I can feel the warmth in your words. That's really special.",
        "It sounds like you really care deeply. That's beautiful.",
        "The affection you're describing is truly heartwarming.",
        "Love makes everything better, doesn't it? I'm happy for you!",
        "There's so much care in what you're saying. Cherish these feelings!"
    ],
    "sadness": [
        "I'm really sorry you're going through this. It's okay to feel sad.",
        "That sounds really hard. I wish I could give you a hug right now.",
        "Hey, it's okay to not be okay. Take your time - I'm here.",
        "I can hear the heaviness in your words. You don't have to go through this alone.",
        "That must be so difficult. Your feelings are completely valid.",
        "I'm sorry you're feeling this way. Sometimes life just... hurts. And that's okay."
    ],
    "surprise": [
        "Whoa, I didn't see that coming! How are you feeling about it?",
        "Wait, really?! That's quite unexpected! Tell me more!",
        "Oh wow! Life sure knows how to throw curveballs! How are you handling it?",
        "That's surprising! Is it the good kind of surprise or...?",
        "Huh! That's definitely not what you expected, right? What do you think?",
        "No way! That must have caught you off guard! How do you feel?"
    ],
    "neutral": [
        "I'm here and ready to chat! What's on your mind?",
        "Hey there! How's your day going?",
        "Tell me what's happening in your world today!",
        "I'm listening! Feel free to share whatever you'd like.",
        "What would you like to talk about? I'm all ears!",
        "How can I help you today? Or we can just chat if you prefer!"
    ]
}

# Follow-up questions to keep conversation going
FOLLOW_UP_QUESTIONS = {
    "anger": [
        "What triggered this feeling?",
        "Has this been building up for a while?",
        "Is there anything that might help you feel better?",
        "Do you want to talk about what happened?"
    ],
    "fear": [
        "What specifically is worrying you the most?",
        "Have you felt this way before?",
        "Is there something I can help you think through?",
        "What would help you feel safer right now?"
    ],
    "joy": [
        "What's the best part about it?",
        "How are you celebrating?",
        "Who else have you shared this with?",
        "What made this happen?"
    ],
    "love": [
        "What do you love most about them?",
        "How long have you felt this way?",
        "That's so sweet! How did you meet?",
        "What's your favorite memory together?"
    ],
    "sadness": [
        "Do you want to talk about what happened?",
        "What usually helps you feel better?",
        "Have you been able to talk to anyone about this?",
        "Is there anything I can do to help?"
    ],
    "surprise": [
        "How are you processing this?",
        "Did you have any idea this might happen?",
        "What's your gut feeling about it?",
        "What do you think will happen next?"
    ]
}

# Conversation continuers for more natural flow
CONVERSATION_CONTINUERS = [
    "By the way,",
    "Also,",
    "You know what?",
    "I was thinking,",
    "Just curious -",
    "One more thing -",
    "Oh, and",
]


def load_data_file(filepath: str) -> pd.DataFrame:
    """
    Load a single data file and parse it into a DataFrame.
    Format expected: text;emotion_label (one label per line in our simplified dataset)
    """
    texts = []
    emotions = []
    
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            # Split by semicolon
            parts = line.rsplit(';', 1)
            if len(parts) == 2:
                text, emotion = parts
                texts.append(text.strip())
                emotions.append([emotion.strip()])  # Wrap in list for multi-label compatibility
    
    df = pd.DataFrame({
        'text': texts,
        'emotions': emotions
    })
    
    return df


def load_all_data(data_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load train, validation, and test datasets.
    """
    train_df = load_data_file(os.path.join(data_dir, 'train.txt'))
    val_df = load_data_file(os.path.join(data_dir, 'val.txt'))
    test_df = load_data_file(os.path.join(data_dir, 'test.txt'))
    
    print(f"Loaded {len(train_df)} training samples")
    print(f"Loaded {len(val_df)} validation samples")
    print(f"Loaded {len(test_df)} test samples")
    
    return train_df, val_df, test_df


def create_label_encoder(emotion_labels: List[str] = None) -> MultiLabelBinarizer:
    """
    Create a MultiLabelBinarizer for emotion encoding.
    """
    if emotion_labels is None:
        emotion_labels = SIMPLE_EMOTION_LABELS
    
    mlb = MultiLabelBinarizer(classes=emotion_labels)
    mlb.fit([emotion_labels])  # Fit with all possible labels
    return mlb


def encode_labels(df: pd.DataFrame, mlb: MultiLabelBinarizer) -> np.ndarray:
    """
    Convert emotion labels to multi-hot encoding.
    """
    return mlb.transform(df['emotions'].tolist())


def clean_text(text: str) -> str:
    """
    Minimal text cleaning for the model.
    """
    # Basic cleaning - preserve most of the text
    text = text.strip()
    # Remove extra whitespace
    text = ' '.join(text.split())
    return text


def compute_class_weights(df: pd.DataFrame, emotion_labels: List[str]) -> np.ndarray:
    """
    Compute class weights for handling imbalanced multi-label data.
    Uses inverse frequency weighting.
    """
    # Count occurrences of each emotion
    emotion_counts = {label: 0 for label in emotion_labels}
    total_samples = len(df)
    
    for emotions in df['emotions']:
        for emotion in emotions:
            if emotion in emotion_counts:
                emotion_counts[emotion] += 1
    
    # Compute weights as inverse frequency (with smoothing)
    weights = []
    for label in emotion_labels:
        count = emotion_counts[label]
        if count == 0:
            weight = 1.0
        else:
            # Inverse frequency with smoothing
            weight = total_samples / (len(emotion_labels) * count)
            # Clip weights to avoid extreme values
            weight = min(max(weight, 0.5), 5.0)
        weights.append(weight)
    
    return np.array(weights)


def augment_text(text: str, augment_prob: float = 0.3) -> str:
    """
    Simple text augmentation techniques:
    - Random word deletion
    - Random word swap
    - Synonym replacement (simple)
    """
    import random
    
    if random.random() > augment_prob:
        return text
    
    words = text.split()
    if len(words) < 3:
        return text
    
    augment_type = random.choice(['delete', 'swap', 'duplicate'])
    
    if augment_type == 'delete':
        # Delete a random word (not first or last)
        if len(words) > 3:
            idx = random.randint(1, len(words) - 2)
            words.pop(idx)
    
    elif augment_type == 'swap':
        # Swap two adjacent words
        if len(words) > 2:
            idx = random.randint(0, len(words) - 2)
            words[idx], words[idx + 1] = words[idx + 1], words[idx]
    
    elif augment_type == 'duplicate':
        # Duplicate a random word
        idx = random.randint(0, len(words) - 1)
        words.insert(idx, words[idx])
    
    return ' '.join(words)


class EmotionDataset(Dataset):
    """
    PyTorch Dataset for emotion classification with optional augmentation.
    """
    
    def __init__(
        self, 
        texts: List[str], 
        labels: np.ndarray, 
        tokenizer, 
        max_length: int = 128,
        augment: bool = False,
        augment_prob: float = 0.3
    ):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.augment = augment
        self.augment_prob = augment_prob
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = clean_text(self.texts[idx])
        
        # Apply augmentation during training
        if self.augment:
            text = augment_text(text, self.augment_prob)
        
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'labels': torch.tensor(self.labels[idx], dtype=torch.float32)
        }


def create_data_loaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    tokenizer,
    mlb: MultiLabelBinarizer,
    batch_size: int = 64,
    max_length: int = 128,
    augment_train: bool = True,
    num_workers: int = 0
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create DataLoaders for training, validation, and testing.
    Includes data augmentation for training set.
    """
    # Encode labels
    train_labels = encode_labels(train_df, mlb)
    val_labels = encode_labels(val_df, mlb)
    test_labels = encode_labels(test_df, mlb)
    
    # Create datasets (augmentation only for training)
    train_dataset = EmotionDataset(
        train_df['text'].tolist(), train_labels, tokenizer, max_length,
        augment=augment_train, augment_prob=0.3
    )
    val_dataset = EmotionDataset(
        val_df['text'].tolist(), val_labels, tokenizer, max_length,
        augment=False
    )
    test_dataset = EmotionDataset(
        test_df['text'].tolist(), test_labels, tokenizer, max_length,
        augment=False
    )
    
    # Create data loaders with optimized settings
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True  # Drop incomplete batches for stability
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader


def save_model_artifacts(
    model,
    tokenizer,
    mlb: MultiLabelBinarizer,
    save_dir: str,
    model_name: str = "emotion_model"
):
    """
    Save all model artifacts for inference.
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # Save the model
    model_path = os.path.join(save_dir, model_name)
    torch.save(model.state_dict(), f"{model_path}.pt")
    
    # Save the tokenizer
    tokenizer.save_pretrained(os.path.join(save_dir, "tokenizer"))
    
    # Save the label encoder
    with open(os.path.join(save_dir, "label_encoder.pkl"), 'wb') as f:
        pickle.dump(mlb, f)
    
    # Save config
    config = {
        'model_name': model_name,
        'num_labels': len(mlb.classes_),
        'emotion_labels': list(mlb.classes_)
    }
    with open(os.path.join(save_dir, "config.json"), 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"Model artifacts saved to {save_dir}")


def load_model_artifacts(save_dir: str):
    """
    Load all model artifacts for inference.
    """
    # Load config
    with open(os.path.join(save_dir, "config.json"), 'r') as f:
        config = json.load(f)
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(os.path.join(save_dir, "tokenizer"))
    
    # Load label encoder
    with open(os.path.join(save_dir, "label_encoder.pkl"), 'rb') as f:
        mlb = pickle.load(f)
    
    return tokenizer, mlb, config


def get_emotion_response(emotions: List[str], probabilities: Dict[str, float] = None) -> str:
    """
    Generate an empathetic response based on detected emotions.
    """
    import random
    
    if not emotions:
        return random.choice(EMPATHETIC_RESPONSES.get("neutral", ["I'm here to listen."]))
    
    # Get the primary emotion (first detected or highest probability)
    primary_emotion = emotions[0]
    
    # Get response templates for this emotion
    responses = EMPATHETIC_RESPONSES.get(primary_emotion, EMPATHETIC_RESPONSES.get("neutral"))
    
    return random.choice(responses)


def format_emotion_output(emotions: List[str], probabilities: Dict[str, float]) -> str:
    """
    Format emotion detection results for display.
    """
    output = "Detected Emotions:\n"
    for emotion in emotions:
        prob = probabilities.get(emotion, 0)
        bar = "█" * int(prob * 20)
        output += f"  {emotion}: {bar} ({prob:.2%})\n"
    return output


class ChatHistory:
    """
    Class to manage chat history with emotion tracking.
    """
    
    def __init__(self):
        self.messages = []
        self.emotion_timeline = []
    
    def add_message(
        self,
        role: str,
        content: str,
        emotions: List[str] = None,
        probabilities: Dict[str, float] = None
    ):
        """Add a message to the history."""
        message = {
            'role': role,
            'content': content,
            'timestamp': pd.Timestamp.now(),
            'emotions': emotions or [],
            'probabilities': probabilities or {}
        }
        self.messages.append(message)
        
        if role == 'user' and emotions:
            self.emotion_timeline.append({
                'timestamp': message['timestamp'],
                'emotions': emotions,
                'probabilities': probabilities
            })
    
    def get_messages(self) -> List[Dict]:
        """Get all messages."""
        return self.messages
    
    def get_emotion_timeline(self) -> List[Dict]:
        """Get emotion timeline data."""
        return self.emotion_timeline
    
    def get_emotion_distribution(self) -> Dict[str, int]:
        """Get the distribution of emotions across all messages."""
        distribution = {}
        for entry in self.emotion_timeline:
            for emotion in entry['emotions']:
                distribution[emotion] = distribution.get(emotion, 0) + 1
        return distribution
    
    def to_dataframe(self) -> pd.DataFrame:
        """Convert history to DataFrame for analysis."""
        return pd.DataFrame(self.messages)
    
    def clear(self):
        """Clear the chat history."""
        self.messages = []
        self.emotion_timeline = []
    
    def save(self, filepath: str):
        """Save chat history to file."""
        data = {
            'messages': [
                {**m, 'timestamp': str(m['timestamp'])} 
                for m in self.messages
            ],
            'emotion_timeline': [
                {**e, 'timestamp': str(e['timestamp'])} 
                for e in self.emotion_timeline
            ]
        }
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
    
    def load(self, filepath: str):
        """Load chat history from file."""
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        self.messages = [
            {**m, 'timestamp': pd.Timestamp(m['timestamp'])} 
            for m in data['messages']
        ]
        self.emotion_timeline = [
            {**e, 'timestamp': pd.Timestamp(e['timestamp'])} 
            for e in data['emotion_timeline']
        ]


if __name__ == "__main__":
    # Test data loading
    data_dir = "data"
    
    if os.path.exists(data_dir):
        train_df, val_df, test_df = load_all_data(data_dir)
        
        print("\nSample training data:")
        print(train_df.head())
        
        print("\nUnique emotions in training set:")
        all_emotions = set()
        for emotions in train_df['emotions']:
            all_emotions.update(emotions)
        print(sorted(all_emotions))
        
        # Test label encoding
        mlb = create_label_encoder(list(all_emotions))
        labels = encode_labels(train_df, mlb)
        print(f"\nLabel shape: {labels.shape}")
        print(f"Label classes: {mlb.classes_}")
