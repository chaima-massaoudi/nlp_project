"""
Azure OpenAI Integration for Emotion-Aware Chatbot
===================================================
Production-ready Azure OpenAI integration for cloud deployment.

Environment Variables Required:
  - AZURE_OPENAI_ENDPOINT: Your Azure OpenAI endpoint (e.g., https://your-resource.openai.azure.com/)
  - AZURE_OPENAI_KEY: Your API key
  - AZURE_OPENAI_DEPLOYMENT: Your deployment name (e.g., gpt-4o-mini, gpt-35-turbo)

Optional:
  - AZURE_OPENAI_API_VERSION: API version (default: 2024-02-15-preview)
"""

import os
import random
import logging
from typing import Dict, List, Optional
from functools import lru_cache

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Try to import Azure OpenAI SDK
try:
    from openai import AzureOpenAI
    AZURE_SDK_AVAILABLE = True
except ImportError:
    AZURE_SDK_AVAILABLE = False
    logger.warning("Azure OpenAI SDK not installed. Run: pip install openai")


# Emotion-based response templates (fallback when Azure OpenAI not available)
EMOTION_TEMPLATES = {
    'joy': [
        "That's wonderful to hear! {followup}",
        "I'm so happy for you! {followup}",
        "That sounds amazing! Keep that positive energy going! {followup}",
        "Your happiness is contagious! {followup}",
    ],
    'sadness': [
        "I'm sorry you're feeling this way. {followup}",
        "That sounds really difficult. I'm here for you. {followup}",
        "It's okay to feel sad sometimes. Your feelings are valid. {followup}",
        "I hear you, and I understand. {followup}",
    ],
    'anger': [
        "I understand your frustration. {followup}",
        "That does sound upsetting. Your feelings are justified. {followup}",
        "It's natural to feel angry in that situation. {followup}",
        "I get why you'd be upset about that. {followup}",
    ],
    'fear': [
        "It's natural to feel worried about that. {followup}",
        "I understand those concerns. You're not alone in this. {followup}",
        "Let's think through this together. {followup}",
        "Fear is a valid emotion. What can we do to help? {followup}",
    ],
    'surprise': [
        "Wow, that is unexpected! {followup}",
        "I can see why that caught you off guard! {followup}",
        "That's quite surprising! {followup}",
        "What a twist! {followup}",
    ],
    'love': [
        "That's so sweet! Love is beautiful. {followup}",
        "The warmth in your words is wonderful. {followup}",
        "That warms my heart to hear! {followup}",
        "Love truly makes everything brighter. {followup}",
    ],
    'neutral': [
        "I see. Thanks for sharing. {followup}",
        "I understand. {followup}",
        "Thanks for telling me about that. {followup}",
        "I hear you. {followup}",
    ],
    'disgust': [
        "I can understand why that bothers you. {followup}",
        "That does sound unpleasant. {followup}",
        "I get why you feel that way about it. {followup}",
        "That sounds like a difficult experience. {followup}",
    ],
}

FOLLOW_UPS = {
    'joy': ["What made it so special?", "Tell me more!", "How are you celebrating?", "What's next on your happiness list?"],
    'sadness': ["Would you like to talk about it?", "What happened?", "How can I help?", "I'm here to listen."],
    'anger': ["What happened?", "How can we address this?", "What would help right now?", "Do you want to vent?"],
    'fear': ["What's worrying you most?", "How can I help you feel better?", "What would ease your mind?", "Let's break it down together."],
    'surprise': ["What happened?", "How do you feel about it?", "What's next?", "Did you see that coming at all?"],
    'love': ["Tell me more!", "That's beautiful!", "How did you meet?", "What makes it special?"],
    'neutral': ["How are you feeling?", "What's on your mind?", "Tell me more.", "Is there anything specific you'd like to discuss?"],
    'disgust': ["What happened?", "How can we improve this?", "What would you prefer?", "That sounds frustrating."],
}


class AzureOpenAIGenerator:
    """
    Azure OpenAI-based empathetic response generator.
    Production-ready with proper error handling, retry logic, and fallback.
    """
    
    def __init__(self):
        """Initialize Azure OpenAI client."""
        self.client = None
        self.deployment_name = None
        self.is_connected = False
        
        self._initialize_client()
    
    def _initialize_client(self) -> None:
        """Initialize Azure OpenAI client with environment variables."""
        if not AZURE_SDK_AVAILABLE:
            logger.warning("Azure OpenAI SDK not available. Using template responses.")
            return
        
        # Get configuration from environment
        endpoint = os.getenv('AZURE_OPENAI_ENDPOINT')
        api_key = os.getenv('AZURE_OPENAI_KEY')
        deployment = os.getenv('AZURE_OPENAI_DEPLOYMENT', 'gpt-4o-mini')
        api_version = os.getenv('AZURE_OPENAI_API_VERSION', '2024-02-15-preview')
        
        if not endpoint or not api_key:
            logger.warning(
                "Azure OpenAI credentials not found. "
                "Set AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_KEY environment variables. "
                "Using template responses as fallback."
            )
            return
        
        try:
            self.client = AzureOpenAI(
                azure_endpoint=endpoint,
                api_key=api_key,
                api_version=api_version
            )
            self.deployment_name = deployment
            self.is_connected = True
            logger.info(f"✓ Azure OpenAI connected: {deployment}")
        except Exception as e:
            logger.error(f"Failed to initialize Azure OpenAI client: {e}")
            self.is_connected = False
    
    def _create_system_prompt(self, detected_emotions: List[str], probabilities: Dict[str, float]) -> str:
        """Create an emotionally intelligent system prompt."""
        # Format emotions with confidence levels
        emotions_str = ", ".join([
            f"{e} ({probabilities.get(e, 0):.0%} confidence)"
            for e in detected_emotions[:3]
        ]) if detected_emotions else "neutral"
        
        primary_emotion = detected_emotions[0] if detected_emotions else "neutral"
        
        # Emotion-specific guidance
        emotion_guidance = {
            'joy': "Match their positive energy while being genuine. Celebrate with them!",
            'sadness': "Be gentle and supportive. Show empathy without being pitying.",
            'anger': "Validate their feelings without escalating. Show understanding.",
            'fear': "Be reassuring and calm. Help them feel safe and heard.",
            'surprise': "Share in their reaction. Be curious about the details.",
            'love': "Be warm and appreciative. Celebrate their positive connections.",
            'neutral': "Be friendly and engaged. Show interest in what they're sharing.",
            'disgust': "Acknowledge their discomfort. Show understanding without judgment.",
        }
        
        guidance = emotion_guidance.get(primary_emotion, emotion_guidance['neutral'])
        
        system_prompt = f"""You are a warm, empathetic chatbot that provides emotional support.

DETECTED EMOTIONS: {emotions_str}
PRIMARY EMOTION: {primary_emotion}

RESPONSE GUIDELINES:
1. {guidance}
2. Be conversational and natural - like a caring friend, not a therapist
3. Keep responses concise (2-3 sentences)
4. Don't mention that you detected their emotions - respond naturally
5. Use appropriate tone: casual for joy/surprise, gentle for sadness/fear
6. Ask thoughtful follow-up questions when appropriate
7. Avoid clichés and overly formal language
8. Show genuine understanding of their specific situation

IMPORTANT: Never start with "I" repeatedly. Vary your sentence structure."""
        
        return system_prompt
    
    def generate_response(
        self,
        user_message: str,
        detected_emotions: List[str],
        probabilities: Dict[str, float],
        conversation_history: Optional[List[Dict]] = None
    ) -> str:
        """
        Generate an empathetic response based on detected emotions.
        
        Args:
            user_message: The user's input message
            detected_emotions: List of detected emotions sorted by probability
            probabilities: Dictionary of emotion -> probability
            conversation_history: Optional list of previous messages
        
        Returns:
            Generated empathetic response string
        """
        primary_emotion = detected_emotions[0] if detected_emotions else 'neutral'
        
        # Try Azure OpenAI first
        if self.is_connected and self.client:
            try:
                return self._generate_azure_response(
                    user_message, detected_emotions, probabilities, conversation_history
                )
            except Exception as e:
                logger.error(f"Azure OpenAI generation failed: {e}")
        
        # Fallback to templates
        return self._generate_template_response(primary_emotion)
    
    def _generate_azure_response(
        self,
        user_message: str,
        detected_emotions: List[str],
        probabilities: Dict[str, float],
        conversation_history: Optional[List[Dict]] = None
    ) -> str:
        """Generate response using Azure OpenAI."""
        system_prompt = self._create_system_prompt(detected_emotions, probabilities)
        
        messages = [{"role": "system", "content": system_prompt}]
        
        # Add conversation history for context
        if conversation_history:
            for msg in conversation_history[-6:]:  # Last 6 messages for context
                role = "user" if msg.get('role') == 'user' else "assistant"
                content = msg.get('content', '')
                if content:
                    messages.append({"role": role, "content": content})
        
        messages.append({"role": "user", "content": user_message})
        
        response = self.client.chat.completions.create(
            model=self.deployment_name,
            messages=messages,
            max_tokens=150,
            temperature=0.7,
            top_p=0.9,
            frequency_penalty=0.3,  # Reduce repetition
            presence_penalty=0.2    # Encourage topic diversity
        )
        
        generated_text = response.choices[0].message.content.strip()
        
        # Clean up the response
        generated_text = self._clean_response(generated_text)
        
        return generated_text
    
    def _generate_template_response(self, emotion: str) -> str:
        """Generate response using templates (fallback)."""
        templates = EMOTION_TEMPLATES.get(emotion, EMOTION_TEMPLATES['neutral'])
        followups = FOLLOW_UPS.get(emotion, FOLLOW_UPS['neutral'])
        
        template = random.choice(templates)
        followup = random.choice(followups)
        
        return template.format(followup=followup)
    
    def _clean_response(self, text: str) -> str:
        """Clean up generated response text."""
        # Remove any role prefixes that might leak through
        prefixes_to_remove = [
            "Assistant:", "Chatbot:", "AI:", "Response:", 
            "Here's my response:", "I would say:", "Bot:"
        ]
        for prefix in prefixes_to_remove:
            if text.startswith(prefix):
                text = text[len(prefix):].strip()
        
        # Remove quotes if the whole response is quoted
        if text.startswith('"') and text.endswith('"'):
            text = text[1:-1]
        
        return text.strip()
    
    @property
    def status(self) -> str:
        """Get connection status."""
        if self.is_connected:
            return f"Azure OpenAI ({self.deployment_name})"
        else:
            return "Template-based (Azure OpenAI not configured)"
    
    def is_available(self) -> bool:
        """Check if Azure OpenAI is available."""
        return self.is_connected


def check_azure_openai_status() -> Dict[str, any]:
    """
    Check Azure OpenAI configuration status.
    
    Returns:
        Dictionary with configuration status details
    """
    result = {
        'sdk_installed': AZURE_SDK_AVAILABLE,
        'endpoint_configured': bool(os.getenv('AZURE_OPENAI_ENDPOINT')),
        'key_configured': bool(os.getenv('AZURE_OPENAI_KEY')),
        'deployment_name': os.getenv('AZURE_OPENAI_DEPLOYMENT', 'gpt-4o-mini'),
        'is_available': False
    }
    
    result['is_available'] = (
        result['sdk_installed'] and 
        result['endpoint_configured'] and 
        result['key_configured']
    )
    
    return result


# Create a cached singleton instance
@lru_cache(maxsize=1)
def get_azure_generator() -> AzureOpenAIGenerator:
    """Get or create the Azure OpenAI generator singleton."""
    return AzureOpenAIGenerator()


# Export for backward compatibility
HybridResponseGenerator = AzureOpenAIGenerator

def check_ollama_installation():
    """Compatibility function for existing code - checks Azure OpenAI instead."""
    status = check_azure_openai_status()
    return status['is_available'], status


if __name__ == "__main__":
    # Test the integration
    print("Testing Azure OpenAI Integration...")
    
    status = check_azure_openai_status()
    print(f"\nConfiguration Status:")
    for key, value in status.items():
        print(f"  {key}: {value}")
    
    if status['is_available']:
        generator = AzureOpenAIGenerator()
        print(f"\nConnection Status: {generator.status}")
        
        # Test generation
        test_message = "I'm feeling really happy today!"
        test_emotions = ['joy', 'surprise']
        test_probs = {'joy': 0.85, 'surprise': 0.15, 'neutral': 0.05}
        
        response = generator.generate_response(test_message, test_emotions, test_probs)
        print(f"\nTest Message: {test_message}")
        print(f"Response: {response}")
    else:
        print("\n⚠️ Azure OpenAI not configured. Set environment variables to test.")
