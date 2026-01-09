# 🎭 Emotion Detection + Emotion-Aware Chatbot System

A complete NLP pipeline for detecting emotions in text and building an empathetic chatbot using the GoEmotions dataset.

## 📋 Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Components](#components)
- [Usage](#usage)
- [Model Training](#model-training)
- [Dashboard](#dashboard)
- [API Reference](#api-reference)

## 🎯 Overview

This project implements:

1. **Emotion Detection Model**: Multi-label emotion classification using DistilBERT
2. **Emotion-Aware Chatbot**: Interactive chatbot that detects emotions and responds empathetically
3. **Streamlit Dashboard**: Visual interface for chatting and tracking emotions over time

### Emotions Detected

The model is trained to detect the following emotions:
- 😠 **Anger**
- 😨 **Fear**
- 😊 **Joy**
- ❤️ **Love**
- 😢 **Sadness**
- 😲 **Surprise**

## 📁 Project Structure

```
nlp_project/
├── data/
│   ├── train.txt          # Training data
│   ├── val.txt             # Validation data
│   └── test.txt            # Test data
├── models/                  # Saved model artifacts (created after training)
│   ├── emotion_model.pt    # Trained model weights
│   ├── tokenizer/          # Saved tokenizer
│   ├── label_encoder.pkl   # Label encoder
│   └── config.json         # Model configuration
├── utils.py                # Utility functions and classes
├── model_training.py       # Model training script
├── emotion_chatbot.py      # Chatbot implementation
├── streamlit_app.py        # Streamlit dashboard
├── requirements.txt        # Python dependencies
└── README.md               # This file
```

## 🔧 Installation

### Prerequisites

- Python 3.8 or higher
- pip or conda package manager
- (Optional) CUDA-compatible GPU for faster training

### Setup

1. **Clone or navigate to the project directory**:
   ```bash
   cd nlp_project
   ```

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   
   # On Windows:
   venv\Scripts\activate
   
   # On Linux/Mac:
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## 🚀 Quick Start

### Option 1: Full Pipeline (Recommended)

```bash
# Step 1: Train the model
python model_training.py --epochs 5

# Step 2: Run the chatbot
python emotion_chatbot.py

# OR Step 2: Launch the dashboard
streamlit run streamlit_app.py
```

### Option 2: Test Without Training

The chatbot includes a fallback rule-based emotion detection system. You can run it without training:

```bash
# Run chatbot (uses rule-based detection if no model found)
python emotion_chatbot.py

# Or launch dashboard
streamlit run streamlit_app.py
```

### Option 3: Deploy to Azure ☁️

See [AZURE_DEPLOYMENT.md](AZURE_DEPLOYMENT.md) for complete cloud deployment instructions.

**Quick Azure Deploy:**
```bash
# Login to Azure
az login

# Build and push Docker image
docker build -t emotion-chatbot .
az acr login --name your-acr-name
docker tag emotion-chatbot your-acr-name.azurecr.io/emotion-chatbot:latest
docker push your-acr-name.azurecr.io/emotion-chatbot:latest

# Deploy to App Service
az webapp create --name emotion-chatbot-app --resource-group your-rg --plan your-plan \
  --deployment-container-image-name your-acr-name.azurecr.io/emotion-chatbot:latest
```

## 🧩 Components

### 1. Data Loading (`utils.py`)

- Loads and parses the GoEmotions dataset
- Converts emotion labels to multi-hot encoding
- Creates PyTorch DataLoaders for training

### 2. Model Training (`model_training.py`)

- Uses DistilBERT as the transformer encoder
- Multi-label classification with BCE loss
- Tracks accuracy, F1 scores, and ROC-AUC

### 3. Chatbot (`emotion_chatbot.py`)

- Detects emotions using the trained model
- Generates empathetic responses using Azure OpenAI
- Maintains conversation history with emotion tracking

### 4. Dashboard (`streamlit_app.py`)

- Interactive chat interface
- Real-time emotion visualization
- Emotion timeline and distribution charts

### 5. Azure Integration

- **`azure_openai_integration.py`**: Azure OpenAI client for empathetic responses
- **`azure_blob_logger.py`**: Analytics logging to Azure Blob Storage

## 📖 Usage

### Training the Model

```bash
# Basic training
python model_training.py

# With custom parameters
python model_training.py \
    --epochs 10 \
    --batch_size 32 \
    --learning_rate 2e-5 \
    --model_name distilbert-base-uncased \
    --output_dir models
```

#### Training Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--data_dir` | `data` | Directory with train/val/test files |
| `--output_dir` | `models` | Where to save model artifacts |
| `--model_name` | `distilbert-base-uncased` | Pretrained model to use |
| `--epochs` | `5` | Number of training epochs |
| `--batch_size` | `16` | Training batch size |
| `--learning_rate` | `2e-5` | Learning rate |
| `--max_length` | `128` | Maximum sequence length |
| `--dropout` | `0.3` | Dropout rate |

### Running the Chatbot

```bash
python emotion_chatbot.py
```

**Commands in chatbot:**
- Type any message to chat
- `history` - View conversation history
- `emotions` - View emotion summary
- `clear` - Clear chat history
- `quit` - Exit the chatbot

### Running the Dashboard

```bash
streamlit run streamlit_app.py
```

The dashboard will open in your browser at `http://localhost:8501`

**Dashboard Features:**
- 💬 **Chat Interface**: Type messages and see responses
- 📈 **Emotion Timeline**: Track emotions across messages
- 🥧 **Emotion Distribution**: Pie chart of emotion frequencies
- 📊 **Current Emotions**: Bar chart of probabilities for latest message
- 🎛️ **Detection Threshold**: Adjust sensitivity of emotion detection

## ☁️ Azure Deployment

### Environment Variables

Set these environment variables for Azure deployment:

| Variable | Required | Description |
|----------|----------|-------------|
| `AZURE_OPENAI_ENDPOINT` | Yes | Your Azure OpenAI endpoint URL |
| `AZURE_OPENAI_KEY` | Yes | Your Azure OpenAI API key |
| `AZURE_OPENAI_DEPLOYMENT` | Yes | Model deployment name (e.g., `gpt-4o-mini`) |
| `AZURE_STORAGE_CONNECTION_STRING` | No | For analytics logging |

### Docker Deployment

```bash
# Build the image
docker build -t emotion-chatbot .

# Run locally with Azure OpenAI
docker run -p 8501:8501 \
  -e AZURE_OPENAI_ENDPOINT="https://your-resource.openai.azure.com/" \
  -e AZURE_OPENAI_KEY="your-key" \
  -e AZURE_OPENAI_DEPLOYMENT="gpt-4o-mini" \
  emotion-chatbot
```

## 📊 Model Performance

After training, the model achieves approximately:

| Metric | Value |
|--------|-------|
| Accuracy | ~85% |
| Micro F1 | ~88% |
| Macro F1 | ~80% |
| ROC-AUC | ~92% |

*Note: Actual performance may vary based on training parameters and hardware.*

## 🔌 API Reference

### EmotionChatbot Class

```python
from emotion_chatbot import EmotionChatbot

# Initialize
chatbot = EmotionChatbot(
    model_dir="models",
    threshold=0.3
)

# Chat
result = chatbot.chat("I'm feeling really happy today!")
print(result['emotions'])      # ['joy']
print(result['probabilities']) # {'joy': 0.92, 'love': 0.15, ...}
print(result['response'])      # Empathetic response from Azure OpenAI

# Get emotion summary
summary = chatbot.get_emotion_summary()

# Get history
history = chatbot.get_history()

# Clear history
chatbot.clear_history()
```

### Azure OpenAI Generator

```python
from azure_openai_integration import AzureOpenAIGenerator

# Initialize (uses environment variables)
generator = AzureOpenAIGenerator()

# Check status
print(generator.status)  # "Azure OpenAI (gpt-4o-mini)"

# Generate response
response = generator.generate_response(
    user_message="I'm feeling sad today",
    detected_emotions=["sadness"],
    probabilities={"sadness": 0.85, "neutral": 0.10}
)
```

### Utility Functions

```python
from utils import (
    load_all_data,
    create_label_encoder,
    create_data_loaders,
    ChatHistory
)

# Load data
train_df, val_df, test_df = load_all_data("data")

# Create label encoder
mlb = create_label_encoder()

# Create data loaders
train_loader, val_loader, test_loader = create_data_loaders(
    train_df, val_df, test_df,
    tokenizer, mlb,
    batch_size=16
)
```

## 🛠️ Troubleshooting

### Common Issues

1. **CUDA Out of Memory**
   - Reduce batch size: `--batch_size 8`
   - Use CPU: The code automatically falls back to CPU

2. **Model Not Found**
   - The chatbot uses rule-based detection as fallback
   - Train the model first: `python model_training.py`

3. **Azure OpenAI Not Working**
   - Check environment variables are set correctly
   - Verify your Azure OpenAI deployment is active
   - Check API key and endpoint are correct

4. **Streamlit Port in Use**
   ```bash
   streamlit run streamlit_app.py --server.port 8502
   ```

5. **Docker Build Fails**
   - Ensure Docker is running
   - Check `.dockerignore` isn't excluding required files
   - Try building with `--no-cache`: `docker build --no-cache -t emotion-chatbot .`

6. **Import Errors**
   - Ensure you're in the project directory
   - Activate your virtual environment
   - Reinstall requirements: `pip install -r requirements.txt`

## 📁 Project Structure

```
nlp_project/
├── .github/
│   └── workflows/
│       └── azure-deploy.yml      # CI/CD pipeline
├── models/
│   ├── emotion_model.pt          # Trained model weights
│   ├── tokenizer/                # Saved tokenizer
│   └── config.json               # Model configuration
├── azure_openai_integration.py   # Azure OpenAI client
├── azure_blob_logger.py          # Azure Blob Storage logging
├── emotion_chatbot.py            # Main chatbot class
├── streamlit_app.py              # Streamlit dashboard
├── model_training.py             # Training script
├── utils.py                      # Utility functions
├── track_utils.py                # Local tracking utilities
├── Dockerfile                    # Container definition
├── requirements_azure.txt        # Azure deployment dependencies
├── requirements.txt              # Local development dependencies
├── .env.template                 # Environment variables template
├── AZURE_DEPLOYMENT.md           # Deployment guide
└── README.md                     # This file
```

## 📝 License

This project is for educational purposes (PFE Project).

## 🙏 Acknowledgments

- [Azure OpenAI Service](https://azure.microsoft.com/products/cognitive-services/openai-service/)
- [HuggingFace Transformers](https://huggingface.co/transformers/)
- [Streamlit](https://streamlit.io/)
- [PyTorch](https://pytorch.org/)

---

Made with ❤️ for emotion-aware AI | Deployed on Microsoft Azure ☁️
