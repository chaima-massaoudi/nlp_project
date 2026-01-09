"""Test emotion detection across all emotion classes."""
from emotion_chatbot import EmotionChatbot

# Initialize chatbot
chatbot = EmotionChatbot(model_dir='models', threshold=0.3, use_ollama=False)

# Test various messages for each emotion
test_messages = [
    # Joy
    'I feel so happy and joyful today!',
    'This is the best day ever, I am thrilled!',
    
    # Sadness
    'I feel so sad and depressed today',
    'I am heartbroken and crying all day',
    
    # Anger
    'I am very angry and frustrated right now',
    'This makes me so furious, I hate this!',
    
    # Fear
    'I am scared and worried about the future',
    'I feel anxious and terrified about tomorrow',
    
    # Love
    'I love you so much, you mean everything to me',
    'My heart is full of love for my family',
    'I really adore my partner, they are wonderful',
    'I cherish every moment with the people I care about',
    
    # Surprise
    'I am so surprised by this unexpected news!',
    'Wow I cannot believe what just happened',
    'This is amazing, I was not expecting that at all!',
    'What a shock, I never saw this coming!'
]

print('Testing emotion detection across all classes:')
print('=' * 80)
for msg in test_messages:
    emotions, probs = chatbot.detect_emotions(msg)
    sorted_probs = sorted(probs.items(), key=lambda x: x[1], reverse=True)
    
    # Determine expected emotion
    msg_lower = msg.lower()
    if 'love' in msg_lower or 'adore' in msg_lower or 'cherish' in msg_lower:
        expected = 'love'
    elif 'surprise' in msg_lower or 'shock' in msg_lower or 'unexpected' in msg_lower or 'believe' in msg_lower:
        expected = 'surprise'
    elif 'happy' in msg_lower or 'joy' in msg_lower or 'thrill' in msg_lower:
        expected = 'joy'
    elif 'sad' in msg_lower or 'depress' in msg_lower or 'heartbroken' in msg_lower:
        expected = 'sadness'
    elif 'angry' in msg_lower or 'furious' in msg_lower or 'hate' in msg_lower:
        expected = 'anger'
    elif 'scared' in msg_lower or 'worried' in msg_lower or 'anxious' in msg_lower or 'terrified' in msg_lower:
        expected = 'fear'
    else:
        expected = '?'
    
    match = '✓' if expected in emotions else '✗'
    print(f'{match} Expected: {expected:10s} | Got: {emotions[0]:10s}')
    print(f'  Message: "{msg[:55]}..."')
    print(f'  All probs: {dict((e, f"{p:.2f}") for e,p in sorted_probs)}')
    print()
