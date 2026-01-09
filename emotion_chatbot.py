"""
Emotion-Aware Chatbot
=====================
Detects emotions in user messages and generates empathetic responses.
Uses Azure OpenAI for AI-powered response generation.

For Azure deployment, set the following environment variables:
  - AZURE_OPENAI_ENDPOINT: Your Azure OpenAI endpoint
  - AZURE_OPENAI_KEY: Your API key
  - AZURE_OPENAI_DEPLOYMENT: Your deployment name (e.g., gpt-4o-mini)
"""

import os
import json
import pickle
import random
import logging
from datetime import datetime
from typing import List, Dict, Tuple, Optional
import numpy as np
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel

from utils import (
    clean_text,
    ChatHistory,
    EMPATHETIC_RESPONSES,
    SIMPLE_EMOTION_LABELS,
    FOLLOW_UP_QUESTIONS,
    CONVERSATION_CONTINUERS
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Import Azure OpenAI integration (primary for production)
AZURE_LLM_AVAILABLE = False
AzureResponseGenerator = None

try:
    from azure_openai_integration import (
        AzureOpenAIGenerator as AzureResponseGenerator,
        check_azure_openai_status
    )
    AZURE_LLM_AVAILABLE = True
except ImportError:
    logger.warning("Azure OpenAI integration not available")

# Compatibility shim for legacy code
def check_ollama_installation():
    """Compatibility function - checks Azure OpenAI instead."""
    if AZURE_LLM_AVAILABLE:
        status = check_azure_openai_status()
        return status['is_available'], status
    return False, {'is_available': False}


class AttentionPooling(nn.Module):
    """Attention-based pooling over sequence tokens."""
    
    def __init__(self, hidden_size: int):
        super(AttentionPooling, self).__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1, bias=False)
        )
    
    def forward(self, hidden_states, attention_mask):
        attention_scores = self.attention(hidden_states).squeeze(-1)
        attention_scores = attention_scores.masked_fill(
            attention_mask == 0, float('-inf')
        )
        attention_weights = torch.softmax(attention_scores, dim=-1)
        pooled = torch.bmm(
            attention_weights.unsqueeze(1), hidden_states
        ).squeeze(1)
        return pooled


class EmotionClassifier(nn.Module):
    """
    Multi-label emotion classifier using transformer encoder.
    Must match the architecture used in training.
    """
    
    def __init__(self, model_name: str, num_labels: int, dropout: float = 0.2):
        super(EmotionClassifier, self).__init__()
        
        self.encoder = AutoModel.from_pretrained(model_name)
        self.hidden_size = self.encoder.config.hidden_size
        
        # Attention pooling
        self.attention_pooling = AttentionPooling(self.hidden_size)
        
        combined_size = self.hidden_size * 2
        
        # Enhanced classification head
        self.pre_classifier = nn.Sequential(
            nn.Linear(combined_size, self.hidden_size),
            nn.LayerNorm(self.hidden_size),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(self.hidden_size, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_labels)
        )
        
        self.num_labels = num_labels
    
    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        hidden_states = outputs.last_hidden_state
        cls_output = hidden_states[:, 0, :]
        attn_output = self.attention_pooling(hidden_states, attention_mask)
        pooled_output = torch.cat([cls_output, attn_output], dim=-1)
        features = self.pre_classifier(pooled_output)
        logits = self.classifier(features)
        return logits


class EmotionChatbot:
    """
    Emotion-aware chatbot that:
    1. Detects emotions in user messages using DistilBERT
    2. Generates empathetic responses via Azure OpenAI
    3. Tracks conversation history with emotion data
    4. Falls back to template responses when Azure is unavailable
    """
    
    def __init__(
        self,
        model_dir: str = "models",
        device: str = None,
        threshold: float = 0.3,
        use_ollama: bool = False,  # Deprecated - kept for compatibility
        ollama_model: str = None   # Deprecated - kept for compatibility
    ):
        """
        Initialize the chatbot.
        
        Args:
            model_dir: Directory containing model artifacts
            device: Device to run inference on (cuda/cpu)
            threshold: Probability threshold for emotion detection
            use_ollama: (Deprecated) Ignored - Azure OpenAI is used instead
            ollama_model: (Deprecated) Ignored - Azure OpenAI is used instead
        """
        self.model_dir = model_dir
        self.threshold = threshold
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Initialize chat history
        self.history = ChatHistory()
        
        # Initialize Azure OpenAI response generator
        self.response_generator = None
        if AZURE_LLM_AVAILABLE and AzureResponseGenerator:
            try:
                self.response_generator = AzureResponseGenerator()
                status = "enabled" if self.response_generator.is_available() else "template fallback"
                logger.info(f"Azure OpenAI integration: {status}")
            except Exception as e:
                logger.error(f"Failed to initialize Azure OpenAI: {e}")
        
        # Load model artifacts
        self._load_model()
        
        logger.info(f"Emotion Chatbot initialized on {self.device}")
        logger.info(f"Emotion labels: {self.emotion_labels}")
    
    def _load_model(self):
        """Load model, tokenizer, and label encoder."""
        # Check if model exists
        model_path = os.path.join(self.model_dir, 'emotion_model.pt')
        config_path = os.path.join(self.model_dir, 'config.json')
        tokenizer_path = os.path.join(self.model_dir, 'tokenizer')
        label_encoder_path = os.path.join(self.model_dir, 'label_encoder.pkl')
        
        if not os.path.exists(model_path):
            print(f"Warning: No trained model found at {model_path}")
            print("Using fallback rule-based emotion detection.")
            self.model = None
            self.tokenizer = None
            self.mlb = None
            self.emotion_labels = SIMPLE_EMOTION_LABELS
            return
        
        # Load config
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        self.emotion_labels = config['emotion_labels']
        model_name = config['model_name']
        num_labels = config['num_labels']
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        
        # Load label encoder
        with open(label_encoder_path, 'rb') as f:
            self.mlb = pickle.load(f)
        
        # Load model
        checkpoint = torch.load(model_path, map_location=self.device)
        
        self.model = EmotionClassifier(
            model_name=model_name,
            num_labels=num_labels,
            dropout=checkpoint['model_config'].get('dropout', 0.3)
        )
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        print(f"Model loaded from {model_path}")
    
    def detect_emotions_rule_based(self, text: str) -> Tuple[List[str], Dict[str, float]]:
        """
        Fallback rule-based emotion detection.
        Used when no trained model is available.
        """
        text_lower = text.lower()
        
        # Emotion keywords
        emotion_keywords = {
            'joy': ['happy', 'glad', 'joyful', 'excited', 'wonderful', 'great', 'amazing', 'love it', 'fantastic', 'awesome'],
            'sadness': ['sad', 'unhappy', 'depressed', 'miserable', 'lonely', 'heartbroken', 'crying', 'tears', 'grief', 'sorry'],
            'anger': ['angry', 'furious', 'annoyed', 'frustrated', 'irritated', 'mad', 'hate', 'outraged', 'pissed'],
            'fear': ['afraid', 'scared', 'terrified', 'anxious', 'worried', 'nervous', 'panic', 'frightened', 'fearful'],
            'surprise': ['surprised', 'shocked', 'amazed', 'astonished', 'unexpected', 'wow', 'unbelievable'],
            'love': ['love', 'adore', 'cherish', 'affection', 'caring', 'devoted', 'romantic']
        }
        
        detected = []
        probabilities = {}
        
        for emotion, keywords in emotion_keywords.items():
            count = sum(1 for kw in keywords if kw in text_lower)
            prob = min(count * 0.3, 1.0) if count > 0 else 0.1
            probabilities[emotion] = prob
            if prob > self.threshold:
                detected.append(emotion)
        
        if not detected:
            # Default to neutral/joy with low confidence
            detected = ['joy']
            probabilities['joy'] = 0.3
        
        return detected, probabilities
    
    def _detect_negation(self, text: str) -> bool:
        """Check if the text contains negation patterns."""
        text_lower = text.lower()
        negation_patterns = [
            "not ", "n't ", "no ", "never ", "nothing ", "nowhere ",
            "neither ", "nobody ", "none ", "isn't", "aren't", "wasn't",
            "weren't", "haven't", "hasn't", "hadn't", "won't", "wouldn't",
            "don't", "doesn't", "didn't", "can't", "couldn't", "shouldn't",
            "mightn't", "mustn't", "ain't", "without ", "barely ", "hardly ",
            "scarcely ", "seldom ", "rarely "
        ]
        return any(neg in text_lower for neg in negation_patterns)
    
    def _apply_negation_flip(self, probabilities: Dict[str, float], text: str) -> Dict[str, float]:
        """
        Flip emotion probabilities when negation is detected.
        E.g., "not happy" should reduce joy and increase sadness.
        """
        # Define emotion opposites/flips
        emotion_flips = {
            'joy': 'sadness',
            'sadness': 'joy',
            'love': 'sadness',
            'anger': 'joy',  # "not angry" could mean calm/happy
            'fear': 'joy',   # "not scared" could mean confident
            'surprise': 'neutral'
        }
        
        # Check for specific negation patterns
        text_lower = text.lower()
        
        # Patterns like "not feeling good/great/happy/well"
        positive_negated = any(pattern in text_lower for pattern in [
            "not feeling good", "not good", "not great", "not happy",
            "not well", "not okay", "not ok", "not fine", "don't feel good",
            "doesn't feel good", "didn't feel good", "not feeling well",
            "don't feel happy", "not feeling happy", "feeling bad",
            "feel bad", "not excited", "not glad"
        ])
        
        # Patterns like "not feeling bad/sad/scared"
        negative_negated = any(pattern in text_lower for pattern in [
            "not sad", "not feeling sad", "not scared", "not afraid",
            "not angry", "not mad", "not upset", "not worried",
            "don't feel sad", "don't feel bad", "not feeling bad"
        ])
        
        new_probs = probabilities.copy()
        
        if positive_negated:
            # "Not feeling good" -> boost sadness, reduce joy
            joy_prob = new_probs.get('joy', 0)
            new_probs['sadness'] = max(new_probs.get('sadness', 0), 0.7, joy_prob)
            new_probs['joy'] = min(new_probs.get('joy', 0) * 0.2, 0.1)
            new_probs['love'] = min(new_probs.get('love', 0) * 0.3, 0.15)
        
        elif negative_negated:
            # "Not feeling sad" -> boost joy, reduce sadness
            sad_prob = new_probs.get('sadness', 0)
            new_probs['joy'] = max(new_probs.get('joy', 0), 0.6, sad_prob)
            new_probs['sadness'] = min(new_probs.get('sadness', 0) * 0.2, 0.1)
            new_probs['fear'] = min(new_probs.get('fear', 0) * 0.3, 0.15)
            new_probs['anger'] = min(new_probs.get('anger', 0) * 0.3, 0.15)
        
        return new_probs
    
    def detect_emotions(self, text: str, use_softmax_display: bool = True) -> Tuple[List[str], Dict[str, float]]:
        """
        Detect emotions in text using the trained model.
        Includes negation handling for better accuracy.
        
        Args:
            text: Input text to analyze
            use_softmax_display: If True, use temperature-scaled softmax for 
                                 better probability distribution display
        
        Returns:
            Tuple of (list of detected emotions, dict of emotion probabilities)
        """
        if self.model is None:
            return self.detect_emotions_rule_based(text)
        
        # Preprocess text
        cleaned_text = clean_text(text)
        
        # Tokenize
        encoding = self.tokenizer(
            cleaned_text,
            truncation=True,
            padding='max_length',
            max_length=128,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)
        
        # Run inference
        with torch.no_grad():
            logits = self.model(input_ids, attention_mask)
            
            # Use sigmoid for detection (multi-label)
            sigmoid_probs = torch.sigmoid(logits).cpu().numpy()[0]
            
            # For display, use temperature-scaled softmax for better distribution
            if use_softmax_display:
                temperature = 2.0  # Higher = more uniform distribution
                softmax_probs = torch.softmax(logits / temperature, dim=-1).cpu().numpy()[0]
                display_probs = softmax_probs
            else:
                display_probs = sigmoid_probs
        
        # Get emotions and probabilities for display
        probabilities = {
            emotion: float(display_probs[i])
            for i, emotion in enumerate(self.emotion_labels)
        }
        
        # Use sigmoid probs for detection (more accurate)
        detection_probs = {
            emotion: float(sigmoid_probs[i])
            for i, emotion in enumerate(self.emotion_labels)
        }
        
        # Apply negation handling
        if self._detect_negation(text):
            probabilities = self._apply_negation_flip(probabilities, text)
            detection_probs = self._apply_negation_flip(detection_probs, text)
        
        # Get detected emotions (above threshold) using sigmoid probs
        detected = [
            emotion for emotion, prob in detection_probs.items()
            if prob > self.threshold
        ]
        
        # Sort detected emotions by probability
        detected.sort(key=lambda e: detection_probs[e], reverse=True)
        
        # If no emotions detected, return the highest probability one
        if not detected:
            max_emotion = max(detection_probs, key=detection_probs.get)
            detected = [max_emotion]
        
        return detected, probabilities
    
    def generate_response(
        self,
        user_message: str,
        emotions: List[str],
        probabilities: Dict[str, float]
    ) -> str:
        """
        Generate a human-like empathetic response based on detected emotions.
        Uses Azure OpenAI when available, otherwise uses enhanced templates.
        """
        if not emotions:
            return random.choice(EMPATHETIC_RESPONSES.get('neutral', ["I'm here to listen."]))
        
        # Try Azure OpenAI first for more human-like responses
        if self.response_generator and self.response_generator.is_available():
            try:
                # Get conversation history for context
                history_messages = [
                    {'role': msg['role'], 'content': msg['content']}
                    for msg in self.history.get_messages()[-6:]  # Last 6 messages
                ]
                
                response = self.response_generator.generate_response(
                    user_message, emotions, probabilities, history_messages
                )
                
                if response:
                    return response
            except Exception as e:
                logger.error(f"Azure OpenAI generation error: {e}")
        
        # Fallback to template-based response
        # Get primary emotion (highest probability)
        primary_emotion = emotions[0]
        primary_prob = probabilities.get(primary_emotion, 0.5)
        
        # Get response templates
        responses = EMPATHETIC_RESPONSES.get(
            primary_emotion,
            EMPATHETIC_RESPONSES.get('neutral', ["I'm here to listen."])
        )
        
        base_response = random.choice(responses)
        
        # Add intensity modifier based on probability
        if primary_prob > 0.8:
            intensity_phrases = {
                'anger': "I can really feel how upset you are. ",
                'sadness': "This seems to be weighing on you heavily. ",
                'joy': "You're absolutely radiating happiness! ",
                'fear': "I can sense this is really troubling you. ",
                'love': "The depth of your feelings is beautiful. ",
                'surprise': "That must have been quite a shock! "
            }
            if primary_emotion in intensity_phrases and random.random() > 0.5:
                base_response = intensity_phrases[primary_emotion] + base_response
        
        # Add emotion acknowledgment if multiple strong emotions detected
        if len(emotions) > 1:
            secondary = emotions[1]
            secondary_prob = probabilities.get(secondary, 0)
            if secondary_prob > 0.3:
                acknowledgments = {
                    'joy': " I also sense some happiness mixed in there.",
                    'sadness': " There's also a hint of sadness I'm picking up on.",
                    'anger': " I can feel some frustration there too.",
                    'fear': " There seems to be some worry underneath as well.",
                    'surprise': " That does sound quite unexpected too.",
                    'love': " I sense warmth and care in your words too."
                }
                if secondary in acknowledgments and random.random() > 0.4:
                    base_response += acknowledgments[secondary]
        
        # Add follow-up question sometimes (50% chance)
        if random.random() > 0.5 and primary_emotion in FOLLOW_UP_QUESTIONS:
            follow_up = random.choice(FOLLOW_UP_QUESTIONS[primary_emotion])
            base_response += f" {follow_up}"
        
        # Check conversation history for context
        recent_emotions = self._get_recent_emotions(3)
        if recent_emotions:
            # If emotion pattern detected (e.g., repeated sadness), add supportive context
            if recent_emotions.count(primary_emotion) >= 2:
                continuity_phrases = {
                    'sadness': " I've noticed you've been feeling down lately. I'm really here for you.",
                    'anger': " It seems like things have been frustrating lately. That's a lot to handle.",
                    'fear': " You've seemed worried for a bit now. Remember, we can work through this together.",
                    'joy': " You've been in great spirits! I love seeing this positive streak!"
                }
                if primary_emotion in continuity_phrases and random.random() > 0.6:
                    base_response += continuity_phrases[primary_emotion]
            
            # If emotion changed dramatically, acknowledge it
            if recent_emotions and recent_emotions[-1] != primary_emotion:
                transitions = {
                    ('sadness', 'joy'): " It's nice to see a shift in your mood!",
                    ('anger', 'joy'): " Glad to see things are looking up!",
                    ('joy', 'sadness'): " It seems like something changed. I'm here if you need me.",
                    ('fear', 'joy'): " You seem more at ease now. That's great!"
                }
                transition_key = (recent_emotions[-1], primary_emotion)
                if transition_key in transitions and random.random() > 0.7:
                    base_response += transitions[transition_key]
        
        return base_response
    
    def _get_recent_emotions(self, n: int = 3) -> List[str]:
        """Get the most recent n detected emotions from history."""
        timeline = self.history.get_emotion_timeline()
        recent = []
        for entry in timeline[-n:]:
            if entry.get('emotions'):
                recent.append(entry['emotions'][0])
        return recent
    
    def chat(self, user_message: str) -> Dict:
        """
        Process a user message and return a response.
        
        Args:
            user_message: The user's input message
            
        Returns:
            Dict containing:
                - response: Bot's response
                - emotions: Detected emotions
                - probabilities: Emotion probabilities
        """
        # Detect emotions
        emotions, probabilities = self.detect_emotions(user_message)
        
        # Generate response
        response = self.generate_response(user_message, emotions, probabilities)
        
        # Store in history
        self.history.add_message(
            role='user',
            content=user_message,
            emotions=emotions,
            probabilities=probabilities
        )
        
        self.history.add_message(
            role='assistant',
            content=response
        )
        
        return {
            'response': response,
            'emotions': emotions,
            'probabilities': probabilities
        }
    
    def get_emotion_summary(self) -> Dict:
        """Get a summary of emotions from the conversation."""
        distribution = self.history.get_emotion_distribution()
        timeline = self.history.get_emotion_timeline()
        
        return {
            'distribution': distribution,
            'timeline': timeline,
            'total_messages': len([m for m in self.history.messages if m['role'] == 'user'])
        }
    
    def clear_history(self):
        """Clear the conversation history."""
        self.history.clear()
    
    def save_history(self, filepath: str):
        """Save conversation history to file."""
        self.history.save(filepath)
    
    def load_history(self, filepath: str):
        """Load conversation history from file."""
        self.history.load(filepath)
    
    def get_history(self) -> List[Dict]:
        """Get the conversation history."""
        return self.history.get_messages()


def main():
    """Interactive chatbot demo."""
    print("=" * 60)
    print("Emotion-Aware Chatbot")
    print("=" * 60)
    print("\nInitializing chatbot...")
    
    # Initialize chatbot
    chatbot = EmotionChatbot(
        model_dir="models",
        threshold=0.3
    )
    
    print("\nChatbot ready! Type 'quit' to exit, 'history' to see conversation history,")
    print("'emotions' for emotion summary, or 'clear' to clear history.\n")
    
    while True:
        try:
            user_input = input("You: ").strip()
            
            if not user_input:
                continue
            
            if user_input.lower() == 'quit':
                print("\nGoodbye! Take care of yourself.")
                break
            
            if user_input.lower() == 'history':
                print("\n--- Conversation History ---")
                for msg in chatbot.get_history():
                    role = "You" if msg['role'] == 'user' else "Bot"
                    print(f"{role}: {msg['content']}")
                    if msg.get('emotions'):
                        print(f"     [Emotions: {', '.join(msg['emotions'])}]")
                print("----------------------------\n")
                continue
            
            if user_input.lower() == 'emotions':
                summary = chatbot.get_emotion_summary()
                print("\n--- Emotion Summary ---")
                print(f"Total messages analyzed: {summary['total_messages']}")
                print("Emotion distribution:")
                for emotion, count in sorted(
                    summary['distribution'].items(),
                    key=lambda x: x[1],
                    reverse=True
                ):
                    bar = "█" * count
                    print(f"  {emotion}: {bar} ({count})")
                print("-----------------------\n")
                continue
            
            if user_input.lower() == 'clear':
                chatbot.clear_history()
                print("Conversation history cleared.\n")
                continue
            
            # Process message
            result = chatbot.chat(user_input)
            
            # Display emotions
            print(f"\n[Detected emotions: {', '.join(result['emotions'])}]")
            top_probs = sorted(
                result['probabilities'].items(),
                key=lambda x: x[1],
                reverse=True
            )[:3]
            for emotion, prob in top_probs:
                bar = "█" * int(prob * 20)
                print(f"  {emotion}: {bar} ({prob:.1%})")
            
            # Display response
            print(f"\nBot: {result['response']}\n")
            
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")
            continue


if __name__ == "__main__":
    main()
