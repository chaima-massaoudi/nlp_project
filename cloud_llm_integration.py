"""
Cloud LLM Integration for Azure Deployment
===========================================
Replaces Ollama with Azure OpenAI or OpenAI API for cloud deployment.
Set environment variables:
  - AZURE_OPENAI_ENDPOINT: Your Azure OpenAI endpoint
  - AZURE_OPENAI_KEY: Your API key
  - AZURE_OPENAI_DEPLOYMENT: Your deployment name (e.g., gpt-35-turbo)

Or for OpenAI directly:
  - OPENAI_API_KEY: Your OpenAI API key
"""

import os
import random
from typing import Dict, List, Optional

# Try Azure OpenAI first, then OpenAI
try:
    from openai import AzureOpenAI, OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False


# Emotion-based response templates (fallback when no API available)
EMOTION_TEMPLATES = {
    'joy': [
        "That's wonderful to hear! {followup}",
        "I'm so happy for you! {followup}",
        "That sounds amazing! {followup}",
    ],
    'sadness': [
        "I'm sorry you're feeling this way. {followup}",
        "That sounds really difficult. I'm here for you. {followup}",
        "It's okay to feel sad sometimes. {followup}",
    ],
    'anger': [
        "I understand your frustration. {followup}",
        "That does sound upsetting. {followup}",
        "Your feelings are valid. {followup}",
    ],
    'fear': [
        "It's natural to feel worried about that. {followup}",
        "I understand those concerns. {followup}",
        "Let's think through this together. {followup}",
    ],
    'surprise': [
        "Wow, that is unexpected! {followup}",
        "I can see why that caught you off guard! {followup}",
        "That's quite surprising! {followup}",
    ],
    'love': [
        "That's so sweet! {followup}",
        "Love is a beautiful thing. {followup}",
        "That warms my heart! {followup}",
    ],
    'neutral': [
        "I see. {followup}",
        "Thanks for sharing that. {followup}",
        "I understand. {followup}",
    ],
    'disgust': [
        "I can understand why that bothers you. {followup}",
        "That does sound unpleasant. {followup}",
        "I get why you feel that way. {followup}",
    ],
}

FOLLOW_UPS = {
    'joy': ["What made it so special?", "Tell me more!", "How are you celebrating?"],
    'sadness': ["Would you like to talk about it?", "What happened?", "How can I help?"],
    'anger': ["What happened?", "How can we address this?", "What would help?"],
    'fear': ["What's worrying you most?", "How can I help you feel better?", "What would ease your mind?"],
    'surprise': ["What happened?", "How do you feel about it?", "What's next?"],
    'love': ["Tell me more!", "That's beautiful!", "How did you meet?"],
    'neutral': ["How are you feeling?", "What's on your mind?", "Tell me more."],
    'disgust': ["What happened?", "How can we improve this?", "What would you prefer?"],
}


class CloudLLMGenerator:
    """
    Cloud-based LLM response generator.
    Supports Azure OpenAI and OpenAI API with fallback to templates.
    """
    
    def __init__(self):
        self.client = None
        self.deployment_name = None
        self.provider = None
        
        # Try Azure OpenAI first
        if OPENAI_AVAILABLE:
            azure_endpoint = os.getenv('AZURE_OPENAI_ENDPOINT')
            azure_key = os.getenv('AZURE_OPENAI_KEY')
            azure_deployment = os.getenv('AZURE_OPENAI_DEPLOYMENT', 'gpt-35-turbo')
            
            if azure_endpoint and azure_key:
                try:
                    self.client = AzureOpenAI(
                        azure_endpoint=azure_endpoint,
                        api_key=azure_key,
                        api_version="2024-02-15-preview"
                    )
                    self.deployment_name = azure_deployment
                    self.provider = 'azure'
                    print("✓ Azure OpenAI connected")
                except Exception as e:
                    print(f"Azure OpenAI connection failed: {e}")
            
            # Try OpenAI if Azure not available
            if not self.client:
                openai_key = os.getenv('OPENAI_API_KEY')
                if openai_key:
                    try:
                        self.client = OpenAI(api_key=openai_key)
                        self.deployment_name = 'gpt-3.5-turbo'
                        self.provider = 'openai'
                        print("✓ OpenAI connected")
                    except Exception as e:
                        print(f"OpenAI connection failed: {e}")
        
        if not self.client:
            print("⚠ No LLM API available - using template responses")
            self.provider = 'template'
    
    def generate_response(
        self,
        user_message: str,
        detected_emotions: List[str],
        probabilities: Dict[str, float],
        conversation_history: Optional[List[Dict]] = None
    ) -> str:
        """Generate an empathetic response based on detected emotions."""
        
        primary_emotion = detected_emotions[0] if detected_emotions else 'neutral'
        
        # Try LLM first
        if self.client and self.provider in ['azure', 'openai']:
            try:
                return self._generate_llm_response(
                    user_message, detected_emotions, probabilities, conversation_history
                )
            except Exception as e:
                print(f"LLM generation failed: {e}")
        
        # Fallback to templates
        return self._generate_template_response(primary_emotion)
    
    def _generate_llm_response(
        self,
        user_message: str,
        detected_emotions: List[str],
        probabilities: Dict[str, float],
        conversation_history: Optional[List[Dict]] = None
    ) -> str:
        """Generate response using LLM API."""
        
        emotions_str = ", ".join(detected_emotions) if detected_emotions else "neutral"
        
        system_prompt = f"""You are an empathetic chatbot that responds to users based on their emotional state.
The user's message has been analyzed and the following emotions were detected: {emotions_str}.

Guidelines:
- Acknowledge the user's emotions naturally
- Be supportive and understanding
- Keep responses concise (1-2 sentences)
- Don't mention that you detected their emotions
- Be warm and conversational"""

        messages = [{"role": "system", "content": system_prompt}]
        
        # Add conversation history
        if conversation_history:
            for msg in conversation_history[-6:]:  # Last 6 messages
                role = "user" if msg.get('role') == 'user' else "assistant"
                messages.append({"role": role, "content": msg.get('content', '')})
        
        messages.append({"role": "user", "content": user_message})
        
        response = self.client.chat.completions.create(
            model=self.deployment_name,
            messages=messages,
            max_tokens=150,
            temperature=0.7
        )
        
        return response.choices[0].message.content.strip()
    
    def _generate_template_response(self, emotion: str) -> str:
        """Generate response using templates (fallback)."""
        templates = EMOTION_TEMPLATES.get(emotion, EMOTION_TEMPLATES['neutral'])
        followups = FOLLOW_UPS.get(emotion, FOLLOW_UPS['neutral'])
        
        template = random.choice(templates)
        followup = random.choice(followups)
        
        return template.format(followup=followup)
    
    @property
    def is_available(self) -> bool:
        """Check if LLM is available."""
        return self.provider in ['azure', 'openai']
    
    @property
    def status(self) -> str:
        """Get connection status."""
        if self.provider == 'azure':
            return f"Azure OpenAI ({self.deployment_name})"
        elif self.provider == 'openai':
            return f"OpenAI ({self.deployment_name})"
        else:
            return "Template-based (no API)"


def check_cloud_llm() -> Dict[str, any]:
    """Check cloud LLM availability."""
    result = {
        'azure_openai': bool(os.getenv('AZURE_OPENAI_ENDPOINT') and os.getenv('AZURE_OPENAI_KEY')),
        'openai': bool(os.getenv('OPENAI_API_KEY')),
        'package_installed': OPENAI_AVAILABLE
    }
    result['any_available'] = result['azure_openai'] or result['openai']
    return result


# For compatibility with existing code
HybridResponseGenerator = CloudLLMGenerator

def check_ollama_installation():
    """Compatibility function - checks cloud LLM instead."""
    status = check_cloud_llm()
    return status['any_available'], status
