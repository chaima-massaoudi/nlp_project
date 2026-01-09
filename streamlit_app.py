"""
Streamlit App for Emotion-Aware Chatbot Dashboard
==================================================
Production-ready Streamlit dashboard for Azure deployment.

Provides:
- Chat interface with Azure OpenAI integration
- Emotion timeline visualization
- Emotion distribution chart
- Emotion probabilities per message
- Monitoring and analytics with Azure Blob Storage

Environment Variables (for Azure deployment):
  - AZURE_OPENAI_ENDPOINT: Your Azure OpenAI endpoint
  - AZURE_OPENAI_KEY: Your API key
  - AZURE_OPENAI_DEPLOYMENT: Your deployment name
  - AZURE_STORAGE_CONNECTION_STRING: (Optional) For analytics logging
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import json
import os
import sys
import uuid
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from emotion_chatbot import EmotionChatbot

# Import Azure Blob logging (primary for production)
try:
    from azure_blob_logger import get_analytics_logger, check_storage_status
    AZURE_LOGGING_AVAILABLE = True
    analytics_logger = get_analytics_logger()
except ImportError:
    AZURE_LOGGING_AVAILABLE = False
    analytics_logger = None
    logger.warning("Azure Blob logging not available")

# Import legacy tracking utilities (fallback)
try:
    from track_utils import (
        add_page_visit, add_prediction, get_emotion_statistics,
        get_all_predictions, create_session, update_session, get_session_stats
    )
    TRACKING_ENABLED = True
except ImportError:
    TRACKING_ENABLED = False

# Page configuration
st.set_page_config(
    page_title="Emotion-Aware Chatbot",
    page_icon="🎭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .emotion-badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        margin: 0.25rem;
        border-radius: 1rem;
        font-size: 0.875rem;
        font-weight: 500;
    }
    .user-message {
        background-color: #e3f2fd;
        padding: 1rem;
        border-radius: 1rem;
        margin: 0.5rem 0;
        border-left: 4px solid #2196f3;
    }
    .bot-message {
        background-color: #f5f5f5;
        padding: 1rem;
        border-radius: 1rem;
        margin: 0.5rem 0;
        border-left: 4px solid #9e9e9e;
    }
    .emotion-card {
        background-color: #ffffff;
        padding: 1rem;
        border-radius: 0.5rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Emotion colors (expanded for 8 emotions)
EMOTION_COLORS = {
    'joy': '#FFD700',
    'sadness': '#4169E1',
    'anger': '#DC143C',
    'fear': '#8B008B',
    'surprise': '#FF8C00',
    'love': '#FF69B4',
    'neutral': '#808080',
    'disgust': '#228B22'
}

# Emotion emojis
EMOTION_EMOJIS = {
    'joy': '😊',
    'sadness': '😢',
    'anger': '😠',
    'fear': '😨',
    'surprise': '😮',
    'love': '💕',
    'neutral': '😐',
    'disgust': '🤮'
}


def get_emotion_color(emotion: str) -> str:
    """Get color for an emotion."""
    return EMOTION_COLORS.get(emotion, '#808080')


def get_emotion_emoji(emotion: str) -> str:
    """Get emoji for an emotion."""
    return EMOTION_EMOJIS.get(emotion, '🎭')


@st.cache_resource
def load_chatbot(threshold: float = 0.2):
    """Load and cache the chatbot."""
    try:
        chatbot = EmotionChatbot(
            model_dir="models",
            threshold=threshold
        )
        return chatbot
    except Exception as e:
        st.error(f"Error loading chatbot: {e}")
        return None


def initialize_session_state():
    """Initialize session state variables."""
    if 'messages' not in st.session_state:
        st.session_state.messages = []
    if 'emotion_timeline' not in st.session_state:
        st.session_state.emotion_timeline = []
    if 'emotion_history' not in st.session_state:
        st.session_state.emotion_history = []


def display_chat_message(message: dict):
    """Display a single chat message."""
    if message['role'] == 'user':
        with st.chat_message("user"):
            st.write(message['content'])
            if message.get('emotions'):
                emotions_str = ", ".join(message['emotions'])
                st.caption(f"🎭 Detected: {emotions_str}")
    else:
        with st.chat_message("assistant"):
            st.write(message['content'])


def create_emotion_timeline_chart(timeline_data: list) -> go.Figure:
    """Create an emotion timeline visualization."""
    if not timeline_data:
        return None
    
    # Prepare data for timeline
    df_data = []
    for i, entry in enumerate(timeline_data):
        for emotion in entry['emotions']:
            prob = entry['probabilities'].get(emotion, 0.5)
            df_data.append({
                'Message': i + 1,
                'Emotion': emotion,
                'Probability': prob,
                'Timestamp': entry['timestamp']
            })
    
    if not df_data:
        return None
    
    df = pd.DataFrame(df_data)
    
    # Create timeline chart
    fig = px.scatter(
        df,
        x='Message',
        y='Emotion',
        size='Probability',
        color='Emotion',
        color_discrete_map=EMOTION_COLORS,
        title='Emotion Timeline',
        size_max=30
    )
    
    fig.update_layout(
        xaxis_title="Message Number",
        yaxis_title="Emotion",
        showlegend=True,
        height=300
    )
    
    return fig


def create_emotion_distribution_chart(distribution: dict) -> go.Figure:
    """Create an emotion distribution pie chart."""
    if not distribution:
        return None
    
    emotions = list(distribution.keys())
    counts = list(distribution.values())
    colors = [get_emotion_color(e) for e in emotions]
    
    fig = go.Figure(data=[go.Pie(
        labels=emotions,
        values=counts,
        hole=0.4,
        marker_colors=colors
    )])
    
    fig.update_layout(
        title='Emotion Distribution',
        showlegend=True,
        height=300
    )
    
    return fig


def create_emotion_probability_chart(probabilities: dict) -> go.Figure:
    """Create a bar chart of emotion probabilities."""
    if not probabilities:
        return None
    
    # Sort by probability descending
    sorted_items = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)
    emotions = [item[0] for item in sorted_items]
    probs = [item[1] for item in sorted_items]
    colors = [get_emotion_color(e) for e in emotions]
    
    fig = go.Figure(data=[
        go.Bar(
            x=emotions,
            y=probs,
            marker_color=colors,
            text=[f'{p:.1%}' for p in probs],
            textposition='outside'
        )
    ])
    
    fig.update_layout(
        title='Emotion Probability Distribution',
        xaxis_title='Emotion',
        yaxis_title='Probability',
        yaxis_range=[0, 1.1],
        height=350,
        showlegend=False
    )
    
    return fig


def main():
    """Main Streamlit app."""
    # Initialize
    initialize_session_state()
    
    # Initialize session tracking
    if 'session_id' not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())[:8]
        if TRACKING_ENABLED:
            create_session(st.session_state.session_id)
    
    # Track page visit
    if TRACKING_ENABLED:
        add_page_visit("Home")
    
    # Header
    st.markdown('<p class="main-header">🎭 Emotion-Aware Chatbot</p>', unsafe_allow_html=True)
    
    # Navigation tabs
    tab1, tab2, tab3 = st.tabs(["💬 Chat", "📊 Monitor", "ℹ️ About"])
    
    # Load chatbot
    chatbot = load_chatbot()
    
    if chatbot is None:
        st.warning("⚠️ Chatbot model not loaded. Using rule-based emotion detection.")
        chatbot = EmotionChatbot(model_dir="models", threshold=0.3)
    
    with tab1:
        render_chat_page(chatbot)
    
    with tab2:
        render_monitor_page()
    
    with tab3:
        render_about_page()


def render_chat_page(chatbot):
    """Render the main chat interface."""
    # Sidebar
    with st.sidebar:
        st.header("📊 Dashboard Controls")
        
        # Threshold slider for emotion detection sensitivity
        threshold = st.slider(
            "🎚️ Emotion Detection Sensitivity",
            min_value=0.1,
            max_value=0.5,
            value=0.2,
            step=0.05,
            help="Lower value = more sensitive (detects more emotions)"
        )
        
        # Update chatbot threshold
        if chatbot is not None:
            chatbot.threshold = threshold
        
        st.markdown("---")
        
        # Clear history button
        if st.button("🗑️ Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.session_state.emotion_timeline = []
            st.session_state.emotion_history = []
            chatbot.clear_history()
            st.rerun()
        
        st.markdown("---")
        
        # Emotion threshold slider
        threshold = st.slider(
            "Detection Threshold",
            min_value=0.1,
            max_value=0.9,
            value=0.3,
            step=0.1,
            help="Minimum probability for emotion detection"
        )
        chatbot.threshold = threshold
        
        st.markdown("---")
        
        # Export history
        if st.button("📥 Export Chat History", use_container_width=True):
            if st.session_state.messages:
                history_json = json.dumps(st.session_state.messages, default=str, indent=2)
                st.download_button(
                    label="Download JSON",
                    data=history_json,
                    file_name=f"chat_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json",
                    use_container_width=True
                )
        
        st.markdown("---")
        
        # Stats
        st.header("📈 Session Stats")
        total_messages = len([m for m in st.session_state.messages if m['role'] == 'user'])
        st.metric("Total Messages", total_messages)
        
        if st.session_state.emotion_history:
            # Calculate emotion counts
            emotion_counts = {}
            for entry in st.session_state.emotion_history:
                for emotion in entry.get('emotions', []):
                    emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1
            
            if emotion_counts:
                dominant_emotion = max(emotion_counts, key=emotion_counts.get)
                st.metric("Dominant Emotion", dominant_emotion.capitalize())
        
        st.markdown("---")
        
        # Sample messages for testing
        st.header("🧪 Test Samples")
        st.caption("Click to copy and paste into chat:")
        
        sample_messages = {
            "😊 Joy": "I'm so happy today, everything is going great!",
            "😢 Sadness": "I feel really sad and down today",
            "😠 Anger": "I'm so frustrated and angry right now!",
            "😨 Fear": "I'm really scared and worried about this",
            "💕 Love": "I love you so much, you mean everything to me",
            "😲 Surprise": "Wow, I can't believe this happened! What a shock!"
        }
        
        for label, message in sample_messages.items():
            st.code(message, language=None)
        st.metric("Total Messages", total_messages)
        
        if st.session_state.emotion_history:
            # Calculate emotion counts
            emotion_counts = {}
            for entry in st.session_state.emotion_history:
                for emotion in entry.get('emotions', []):
                    emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1
            
            if emotion_counts:
                dominant_emotion = max(emotion_counts, key=emotion_counts.get)
                st.metric("Dominant Emotion", dominant_emotion.capitalize())
    
    # Main content area with columns
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("💬 Chat")
        
        # Chat container
        chat_container = st.container()
        
        with chat_container:
            # Display existing messages
            for message in st.session_state.messages:
                display_chat_message(message)
        
        # Chat input
        if prompt := st.chat_input("How are you feeling today?"):
            # Add user message
            result = chatbot.chat(prompt)
            
            user_message = {
                'role': 'user',
                'content': prompt,
                'emotions': result['emotions'],
                'probabilities': result['probabilities'],
                'timestamp': datetime.now()
            }
            st.session_state.messages.append(user_message)
            
            # Add to emotion history
            st.session_state.emotion_history.append({
                'emotions': result['emotions'],
                'probabilities': result['probabilities'],
                'timestamp': datetime.now()
            })
            
            # Add to timeline
            st.session_state.emotion_timeline.append({
                'emotions': result['emotions'],
                'probabilities': result['probabilities'],
                'timestamp': datetime.now()
            })
            
            # Add bot response
            bot_message = {
                'role': 'assistant',
                'content': result['response'],
                'timestamp': datetime.now()
            }
            st.session_state.messages.append(bot_message)
            
            st.rerun()
    
    with col2:
        st.header("📊 Emotion Analysis")
        
        # Tabs for different visualizations
        tab1, tab2, tab3 = st.tabs(["📈 Timeline", "🥧 Distribution", "📊 Current"])
        
        with tab1:
            if st.session_state.emotion_timeline:
                timeline_fig = create_emotion_timeline_chart(st.session_state.emotion_timeline)
                if timeline_fig:
                    st.plotly_chart(timeline_fig, use_container_width=True)
            else:
                st.info("Start chatting to see the emotion timeline!")
        
        with tab2:
            if st.session_state.emotion_history:
                # Calculate distribution
                distribution = {}
                for entry in st.session_state.emotion_history:
                    for emotion in entry.get('emotions', []):
                        distribution[emotion] = distribution.get(emotion, 0) + 1
                
                dist_fig = create_emotion_distribution_chart(distribution)
                if dist_fig:
                    st.plotly_chart(dist_fig, use_container_width=True)
            else:
                st.info("Start chatting to see the emotion distribution!")
        
        with tab3:
            if st.session_state.emotion_history:
                latest = st.session_state.emotion_history[-1]
                prob_fig = create_emotion_probability_chart(latest['probabilities'])
                if prob_fig:
                    st.plotly_chart(prob_fig, use_container_width=True)
                
                # Show detected emotions
                st.subheader("Detected Emotions")
                for emotion in latest['emotions']:
                    prob = latest['probabilities'].get(emotion, 0)
                    color = get_emotion_color(emotion)
                    emoji = get_emotion_emoji(emotion)
                    st.markdown(
                        f"<span style='background-color: {color}; color: white; "
                        f"padding: 0.25rem 0.5rem; border-radius: 0.5rem; margin: 0.25rem;'>"
                        f"{emoji} {emotion.capitalize()}: {prob:.1%}</span>",
                        unsafe_allow_html=True
                    )
            else:
                st.info("Start chatting to see emotion probabilities!")


def render_monitor_page():
    """Render the monitoring/analytics page."""
    st.header("📊 Emotion Analytics Monitor")
    
    if TRACKING_ENABLED:
        add_page_visit("Monitor")
    
    if not TRACKING_ENABLED:
        st.warning("Tracking is not enabled. Install track_utils.py to enable monitoring.")
        return
    
    # Get statistics
    stats = get_emotion_statistics()
    
    # Overview metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Predictions", stats['total_predictions'])
    
    with col2:
        if stats['by_emotion']:
            top_emotion = max(stats['by_emotion'].items(), key=lambda x: x[1]['count'])[0]
            st.metric("Most Common Emotion", top_emotion.capitalize())
        else:
            st.metric("Most Common Emotion", "N/A")
    
    with col3:
        ollama_count = stats['by_source'].get('ollama', 0)
        template_count = stats['by_source'].get('template', 0)
        total_responses = ollama_count + template_count
        ollama_pct = (ollama_count / total_responses * 100) if total_responses > 0 else 0
        st.metric("Ollama Usage", f"{ollama_pct:.0f}%")
    
    with col4:
        session_stats = get_session_stats()
        st.metric("Total Sessions", session_stats['total_sessions'])
    
    st.markdown("---")
    
    # Charts
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Emotion Distribution")
        if stats['by_emotion']:
            emotions = list(stats['by_emotion'].keys())
            counts = [stats['by_emotion'][e]['count'] for e in emotions]
            colors = [get_emotion_color(e) for e in emotions]
            
            fig = go.Figure(data=[go.Pie(
                labels=emotions,
                values=counts,
                hole=0.4,
                marker_colors=colors
            )])
            fig.update_layout(height=350)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No data yet. Start chatting to see analytics!")
    
    with col2:
        st.subheader("Average Confidence by Emotion")
        if stats['by_emotion']:
            emotions = list(stats['by_emotion'].keys())
            confidences = [stats['by_emotion'][e]['avg_confidence'] for e in emotions]
            colors = [get_emotion_color(e) for e in emotions]
            
            fig = go.Figure(data=[go.Bar(
                x=emotions,
                y=confidences,
                marker_color=colors,
                text=[f'{c:.1%}' for c in confidences],
                textposition='outside'
            )])
            fig.update_layout(
                yaxis_range=[0, 1],
                height=350
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No data yet.")
    
    st.markdown("---")
    
    # Recent predictions table
    st.subheader("Recent Predictions")
    predictions = get_all_predictions(limit=20)
    
    if predictions:
        df = pd.DataFrame([
            {
                'Time': p['timestamp'],
                'Text': p['user_text'][:50] + '...' if len(p['user_text']) > 50 else p['user_text'],
                'Emotion': p['predicted_emotion'],
                'Confidence': f"{p['confidence']:.1%}",
                'Source': p['response_source'] or 'N/A'
            }
            for p in predictions
        ])
        st.dataframe(df, use_container_width=True)
    else:
        st.info("No predictions recorded yet.")


def render_about_page():
    """Render the about page."""
    if TRACKING_ENABLED:
        add_page_visit("About")
    
    st.header("ℹ️ About This Chatbot")
    
    st.markdown("""
    ## 🎭 Emotion-Aware Chatbot
    
    This chatbot uses advanced NLP to detect emotions in your messages and respond with empathy.
    
    ### Features:
    - **8 Emotion Detection**: Joy, Sadness, Anger, Fear, Surprise, Love, Neutral, Disgust
    - **AI-Powered Responses**: Uses Azure OpenAI (GPT-4o-mini) for human-like responses
    - **Real-time Analytics**: Track emotion patterns over time
    - **Negation Handling**: Understands phrases like "not happy" correctly
    - **Cloud-Native**: Deployed on Azure App Service with full scalability
    
    ### Technology Stack:
    - **Model**: DistilBERT fine-tuned for emotion classification
    - **Framework**: PyTorch + Transformers
    - **LLM**: Azure OpenAI (GPT-4o-mini / GPT-3.5-turbo)
    - **UI**: Streamlit with Plotly visualizations
    - **Cloud**: Microsoft Azure (App Service, Container Registry, Blob Storage)
    
    ### Azure Services Used:
    - **Azure App Service**: Hosts the containerized application
    - **Azure Container Registry**: Stores Docker images
    - **Azure OpenAI**: Generates empathetic responses
    - **Azure Blob Storage**: Stores analytics and logs
    - **Azure Key Vault**: Secures API keys and secrets
    
    ### Emotions Detected:
    """)
    
    # Display all emotions with emojis
    emotion_cols = st.columns(4)
    emotions = ['joy', 'sadness', 'anger', 'fear', 'surprise', 'love', 'neutral', 'disgust']
    
    for i, emotion in enumerate(emotions):
        with emotion_cols[i % 4]:
            emoji = get_emotion_emoji(emotion)
            color = get_emotion_color(emotion)
            st.markdown(
                f"<div style='background-color: {color}; color: white; "
                f"padding: 0.5rem; border-radius: 0.5rem; text-align: center; margin: 0.25rem;'>"
                f"{emoji} {emotion.capitalize()}</div>",
                unsafe_allow_html=True
            )
    
    st.markdown("""
    ---
    ### How to Use:
    1. Type your message in the chat input
    2. The chatbot will detect your emotions
    3. You'll receive an empathetic response
    4. Check the Monitor tab for analytics
    
    ### Tips:
    - Be expressive! The more context you provide, the better the detection
    - Try different emotions to see how the chatbot responds
    - Check the probability chart to see confidence levels
    """)


if __name__ == "__main__":
    main()
