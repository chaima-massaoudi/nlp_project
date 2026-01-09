#!/bin/bash

# Azure App Service startup script for Streamlit
echo "Starting Emotion Chatbot..."

# Install dependencies if needed
pip install -r requirements_azure.txt

# Run Streamlit on port 8000 (Azure default)
streamlit run streamlit_app.py --server.port 8000 --server.address 0.0.0.0 --server.headless true
