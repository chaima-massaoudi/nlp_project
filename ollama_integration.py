"""
Ollama Integration for Human-like Emotion-Aware Responses
Uses local LLM to generate natural, empathetic responses
"""

import os
import json
import requests
from typing import List, Dict, Optional, Tuple
import random


class OllamaResponseGenerator:
    """Generate human-like responses using Ollama local LLM."""
    
    def __init__(
        self,
        model: str = "llama3.2",  # or "mistral", "llama2", "phi"
        base_url: str = "http://localhost:11434",
        timeout: int = 30
    ):
        self.model = model
        self.base_url = base_url
        self.timeout = timeout
        self.available = self._check_availability()
        
        if self.available:
            print(f"✓ Ollama connected: {model}")
        else:
            print("✗ Ollama not available - using template responses")
    
    def _check_availability(self) -> bool:
        """Check if Ollama is running."""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return response.status_code == 200
        except:
            return False
    
    def _create_emotion_prompt(
        self,
        user_message: str,
        detected_emotions: List[str],
        probabilities: Dict[str, float],
        conversation_history: List[Dict] = None
    ) -> str:
        """Create a prompt for the LLM to generate an empathetic response."""
        
        # Format emotions with confidence
        emotion_str = ", ".join([
            f"{e} ({probabilities.get(e, 0):.0%})" 
            for e in detected_emotions[:3]
        ])
        
        # Build conversation context
        context = ""
        if conversation_history and len(conversation_history) > 0:
            recent = conversation_history[-4:]  # Last 4 messages
            context = "\nRecent conversation:\n"
            for msg in recent:
                role = "User" if msg.get('role') == 'user' else "You"
                context += f"{role}: {msg.get('content', '')[:100]}\n"
        
        prompt = f"""You are a warm, empathetic emotional support chatbot. Your role is to:
1. Acknowledge the user's emotions genuinely
2. Respond with understanding and compassion
3. Ask thoughtful follow-up questions when appropriate
4. Keep responses conversational and natural (2-4 sentences)
5. Avoid being overly formal or robotic

The user said: "{user_message}"

Detected emotions: {emotion_str}
{context}
Guidelines:
- Be warm and genuine, like talking to a caring friend
- Match the emotional tone (don't be overly cheerful if they're sad)
- Use natural language, contractions, and casual expressions
- Show you understand their specific situation
- If they're struggling, offer support without being preachy

Respond naturally and empathetically:"""
        
        return prompt
    
    def generate_response(
        self,
        user_message: str,
        detected_emotions: List[str],
        probabilities: Dict[str, float],
        conversation_history: List[Dict] = None
    ) -> Optional[str]:
        """Generate a response using Ollama."""
        
        if not self.available:
            return None
        
        prompt = self._create_emotion_prompt(
            user_message, detected_emotions, probabilities, conversation_history
        )
        
        try:
            response = requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.8,
                        "top_p": 0.9,
                        "max_tokens": 150
                    }
                },
                timeout=self.timeout
            )
            
            if response.status_code == 200:
                result = response.json()
                generated_text = result.get('response', '').strip()
                
                # Clean up the response
                generated_text = self._clean_response(generated_text)
                
                if generated_text and len(generated_text) > 10:
                    return generated_text
            
            return None
            
        except Exception as e:
            print(f"Ollama error: {e}")
            return None
    
    def _clean_response(self, text: str) -> str:
        """Clean up the generated response."""
        # Remove any role prefixes
        prefixes_to_remove = [
            "Assistant:", "Chatbot:", "AI:", "Response:", 
            "Here's my response:", "I would say:"
        ]
        for prefix in prefixes_to_remove:
            if text.startswith(prefix):
                text = text[len(prefix):].strip()
        
        # Remove quotes if the whole response is quoted
        if text.startswith('"') and text.endswith('"'):
            text = text[1:-1]
        
        # Limit length
        sentences = text.split('. ')
        if len(sentences) > 4:
            text = '. '.join(sentences[:4]) + '.'
        
        return text.strip()
    
    def is_available(self) -> bool:
        """Check if Ollama is available."""
        return self.available


class HybridResponseGenerator:
    """
    Hybrid response generator that uses Ollama when available,
    falls back to enhanced templates otherwise.
    """
    
    def __init__(
        self,
        use_ollama: bool = True,
        ollama_model: str = "llama3.2"
    ):
        self.ollama = None
        if use_ollama:
            self.ollama = OllamaResponseGenerator(model=ollama_model)
        
        # Enhanced template responses as fallback
        self.templates = self._load_templates()
    
    def _load_templates(self) -> Dict[str, List[str]]:
        """Load template responses."""
        return {
            "joy": [
                "That's so wonderful to hear! 🎉 What's making today so great for you?",
                "Your happiness is contagious! I'd love to hear more about what's going on!",
                "Oh that's amazing! You totally deserve to feel this good!",
                "I can feel your excitement! Tell me everything!",
                "This made me smile! What's the best part about it?"
            ],
            "sadness": [
                "I'm really sorry you're going through this. I'm here for you. 💙",
                "That sounds so tough. It's okay to feel this way - your feelings are valid.",
                "I wish I could give you a hug right now. Want to talk about it?",
                "Hey, I hear you. Sometimes things just hurt, and that's okay.",
                "I can feel the heaviness in your words. You're not alone in this."
            ],
            "anger": [
                "Ugh, that sounds so frustrating! I'd be upset too. What happened?",
                "I can totally understand why you're angry. That's really not okay.",
                "That would make anyone mad! Want to vent about it?",
                "Your frustration is completely valid. That's a lot to deal with.",
                "I hear you. Sometimes things just aren't fair. I'm here to listen."
            ],
            "fear": [
                "I understand feeling scared. I'm right here with you. 💙",
                "That does sound worrying. But you know what? You're stronger than you think.",
                "It's okay to feel anxious. What's weighing on you the most?",
                "Fear can be so overwhelming. Want to talk through what's worrying you?",
                "I get it - uncertainty is really hard. Let's work through this together."
            ],
            "love": [
                "Aww, that's so beautiful! Love really is the best feeling.",
                "I can feel the warmth in your words. That's really special! 💕",
                "It sounds like you really care deeply. That's wonderful.",
                "Love makes everything better, doesn't it? Tell me more!",
                "There's so much care in what you're saying. Cherish these feelings!"
            ],
            "surprise": [
                "Whoa, I didn't see that coming! How are you processing it all?",
                "Wait, really?! That's wild! Is it a good surprise or...?",
                "Life really threw you a curveball! How do you feel about it?",
                "That's definitely unexpected! What's your gut telling you?",
                "No way! That must have caught you completely off guard!"
            ],
            "neutral": [
                "Hey there! I'm here and ready to chat. What's on your mind?",
                "How's your day going? I'd love to hear about it!",
                "I'm listening! Feel free to share whatever you'd like.",
                "What would you like to talk about today?",
                "Tell me what's happening in your world!"
            ],
            "disgust": [
                "Ugh, I can totally understand why that would bother you!",
                "That does sound pretty unpleasant. I get your reaction.",
                "Yuck! Some things are just really off-putting, aren't they?",
                "I can sense the disgust in your words. That must have been awful.",
                "That's definitely not okay. Your reaction makes total sense."
            ]
        }
    
    def generate(
        self,
        user_message: str,
        detected_emotions: List[str],
        probabilities: Dict[str, float],
        conversation_history: List[Dict] = None
    ) -> Tuple[str, str]:
        """
        Generate a response.
        Returns: (response, source) where source is 'ollama' or 'template'
        """
        
        # Try Ollama first
        if self.ollama and self.ollama.is_available():
            response = self.ollama.generate_response(
                user_message, detected_emotions, probabilities, conversation_history
            )
            if response:
                return response, 'ollama'
        
        # Fallback to templates
        primary_emotion = detected_emotions[0] if detected_emotions else 'joy'
        templates = self.templates.get(primary_emotion, self.templates['joy'])
        response = random.choice(templates)
        
        # Add secondary emotion acknowledgment sometimes
        if len(detected_emotions) > 1 and random.random() > 0.5:
            secondary = detected_emotions[1]
            additions = {
                'joy': " I also sense some happiness mixed in there!",
                'sadness': " There's also a hint of sadness I'm picking up on.",
                'anger': " I can feel some frustration there too.",
                'fear': " There seems to be some worry underneath as well.",
                'love': " I sense warmth and care in your words too.",
                'surprise': " That does sound quite unexpected too!"
            }
            if secondary in additions:
                response += additions[secondary]
        
        return response, 'template'


def check_ollama_installation() -> Dict:
    """Check Ollama installation and available models."""
    result = {
        'installed': False,
        'running': False,
        'models': []
    }
    
    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        if response.status_code == 200:
            result['installed'] = True
            result['running'] = True
            data = response.json()
            result['models'] = [m['name'] for m in data.get('models', [])]
    except:
        pass
    
    return result


def install_ollama_instructions():
    """Print instructions for installing Ollama."""
    print("""
╔════════════════════════════════════════════════════════════════╗
║                    OLLAMA INSTALLATION                         ║
╠════════════════════════════════════════════════════════════════╣
║                                                                ║
║  To enable AI-powered responses, install Ollama:               ║
║                                                                ║
║  1. Download from: https://ollama.ai                           ║
║                                                                ║
║  2. Install and run Ollama                                     ║
║                                                                ║
║  3. Pull a model (in terminal):                                ║
║     ollama pull llama3.2                                       ║
║     OR                                                         ║
║     ollama pull mistral                                        ║
║     OR                                                         ║
║     ollama pull phi                                            ║
║                                                                ║
║  4. Restart the chatbot application                            ║
║                                                                ║
║  Without Ollama: The chatbot will use template responses       ║
║                                                                ║
╚════════════════════════════════════════════════════════════════╝
""")


if __name__ == "__main__":
    # Test Ollama connection
    print("Checking Ollama installation...")
    status = check_ollama_installation()
    
    if status['running']:
        print(f"✓ Ollama is running!")
        print(f"  Available models: {status['models']}")
        
        # Test generation
        generator = HybridResponseGenerator(use_ollama=True)
        response, source = generator.generate(
            "I'm feeling really sad today, nothing seems to be going right",
            ["sadness"],
            {"sadness": 0.85, "fear": 0.3},
            None
        )
        print(f"\nTest response ({source}):")
        print(f"  {response}")
    else:
        print("✗ Ollama not detected")
        install_ollama_instructions()
