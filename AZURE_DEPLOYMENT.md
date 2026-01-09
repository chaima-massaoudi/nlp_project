# 🚀 Emotion Chatbot - Azure Deployment Guide

## Complete Guide for Deploying to Microsoft Azure

This document provides step-by-step instructions for deploying the Emotion-Aware Chatbot to Azure App Service with Azure OpenAI integration.

---

## 📋 Table of Contents

1. [Prerequisites](#prerequisites)
2. [Architecture Overview](#architecture-overview)
3. [Azure Resource Setup](#azure-resource-setup)
4. [Container Registry Setup](#container-registry-setup)
5. [Azure OpenAI Setup](#azure-openai-setup)
6. [Build and Deploy](#build-and-deploy)
7. [Environment Configuration](#environment-configuration)
8. [CI/CD with GitHub Actions](#cicd-with-github-actions)
9. [Monitoring & Logging](#monitoring--logging)
10. [Troubleshooting](#troubleshooting)
11. [Cost Optimization](#cost-optimization)

---

## 📋 Prerequisites

Before starting, ensure you have:

- ✅ **Azure Subscription** (Student/Free tier works)
- ✅ **Azure CLI** installed ([Download](https://docs.microsoft.com/cli/azure/install-azure-cli))
- ✅ **Docker** installed ([Download](https://docs.docker.com/get-docker/))
- ✅ **Git** installed
- ✅ Access to **Azure OpenAI** (request access at [aka.ms/oai/access](https://aka.ms/oai/access))

---

## 🏗️ Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                        AZURE CLOUD                               │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────────┐    ┌─────────────────┐    ┌───────────────┐  │
│  │   GitHub     │───▶│ Azure Container │───▶│  Azure App    │  │
│  │   Actions    │    │   Registry      │    │   Service     │  │
│  │   (CI/CD)    │    │   (ACR)         │    │   (Linux)     │  │
│  └──────────────┘    └─────────────────┘    └───────┬───────┘  │
│                                                      │          │
│                                              ┌───────▼───────┐  │
│  ┌──────────────┐    ┌─────────────────┐    │   Streamlit   │  │
│  │ Azure Key    │───▶│  Azure OpenAI   │◀───│   Dashboard   │  │
│  │    Vault     │    │  (GPT-4o-mini)  │    │   + PyTorch   │  │
│  └──────────────┘    └─────────────────┘    └───────┬───────┘  │
│                                                      │          │
│                      ┌─────────────────┐             │          │
│                      │  Azure Blob     │◀────────────┘          │
│                      │  Storage        │                        │
│                      │  (Analytics)    │                        │
│                      └─────────────────┘                        │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

---

## 🔧 Azure Resource Setup

### Step 1: Login to Azure

```bash
# Login to Azure
az login

# Set your subscription (if you have multiple)
az account set --subscription "Your Subscription Name"

# Verify login
az account show
```

### Step 2: Create Resource Group

```bash
# Define variables
RESOURCE_GROUP="emotion-chatbot-rg"
LOCATION="eastus"  # Choose: eastus, westus2, westeurope, etc.

# Create resource group
az group create \
  --name $RESOURCE_GROUP \
  --location $LOCATION

echo "✓ Resource group created: $RESOURCE_GROUP"
```

### Step 3: Create App Service Plan

```bash
# For student/development (cheaper)
az appservice plan create \
  --name emotion-chatbot-plan \
  --resource-group $RESOURCE_GROUP \
  --sku B1 \
  --is-linux

# For production (better performance)
# az appservice plan create \
#   --name emotion-chatbot-plan \
#   --resource-group $RESOURCE_GROUP \
#   --sku P1V2 \
#   --is-linux

echo "✓ App Service plan created"
```

---

## 📦 Container Registry Setup

### Step 4: Create Azure Container Registry

```bash
ACR_NAME="emotionchatbotacr"  # Must be globally unique, lowercase

# Create ACR
az acr create \
  --name $ACR_NAME \
  --resource-group $RESOURCE_GROUP \
  --sku Basic \
  --admin-enabled true

# Get ACR credentials
az acr credential show --name $ACR_NAME

echo "✓ Container Registry created: $ACR_NAME.azurecr.io"
```

### Step 5: Build and Push Docker Image

```bash
# Login to ACR
az acr login --name $ACR_NAME

# Build the image locally
docker build -t emotion-chatbot:latest .

# Tag for ACR
docker tag emotion-chatbot:latest $ACR_NAME.azurecr.io/emotion-chatbot:latest

# Push to ACR
docker push $ACR_NAME.azurecr.io/emotion-chatbot:latest

echo "✓ Docker image pushed to ACR"
```

**Alternative: Build directly on ACR (no local Docker needed)**

```bash
az acr build \
  --registry $ACR_NAME \
  --image emotion-chatbot:latest \
  .
```

---

## 🤖 Azure OpenAI Setup

### Step 6: Create Azure OpenAI Resource

```bash
# Create OpenAI resource
az cognitiveservices account create \
  --name emotion-chatbot-openai \
  --resource-group $RESOURCE_GROUP \
  --kind OpenAI \
  --sku S0 \
  --location eastus \
  --yes

# Get the endpoint
az cognitiveservices account show \
  --name emotion-chatbot-openai \
  --resource-group $RESOURCE_GROUP \
  --query "properties.endpoint" -o tsv

# Get the API key
az cognitiveservices account keys list \
  --name emotion-chatbot-openai \
  --resource-group $RESOURCE_GROUP \
  --query "key1" -o tsv
```

### Step 7: Deploy a Model

Go to [Azure OpenAI Studio](https://oai.azure.com/) and:

1. Select your resource
2. Go to **Deployments** → **Create new deployment**
3. Choose model: `gpt-4o-mini` or `gpt-35-turbo`
4. Set deployment name: `gpt-4o-mini` (remember this name!)
5. Click **Create**

---

## 🚀 Build and Deploy

### Step 8: Create Web App

```bash
WEBAPP_NAME="emotion-chatbot-app"  # Must be globally unique

# Create Web App from container
az webapp create \
  --name $WEBAPP_NAME \
  --resource-group $RESOURCE_GROUP \
  --plan emotion-chatbot-plan \
  --deployment-container-image-name $ACR_NAME.azurecr.io/emotion-chatbot:latest

# Configure ACR authentication
az webapp config container set \
  --name $WEBAPP_NAME \
  --resource-group $RESOURCE_GROUP \
  --docker-custom-image-name $ACR_NAME.azurecr.io/emotion-chatbot:latest \
  --docker-registry-server-url https://$ACR_NAME.azurecr.io \
  --docker-registry-server-user $(az acr credential show --name $ACR_NAME --query username -o tsv) \
  --docker-registry-server-password $(az acr credential show --name $ACR_NAME --query "passwords[0].value" -o tsv)

echo "✓ Web App created: https://$WEBAPP_NAME.azurewebsites.net"
```

---

## ⚙️ Environment Configuration

### Step 9: Configure Environment Variables

```bash
# Get your Azure OpenAI credentials
OPENAI_ENDPOINT="https://emotion-chatbot-openai.openai.azure.com/"
OPENAI_KEY="your-api-key-here"
OPENAI_DEPLOYMENT="gpt-4o-mini"

# Set environment variables
az webapp config appsettings set \
  --name $WEBAPP_NAME \
  --resource-group $RESOURCE_GROUP \
  --settings \
    AZURE_OPENAI_ENDPOINT="$OPENAI_ENDPOINT" \
    AZURE_OPENAI_KEY="$OPENAI_KEY" \
    AZURE_OPENAI_DEPLOYMENT="$OPENAI_DEPLOYMENT" \
    WEBSITES_PORT="8501" \
    PYTHONUNBUFFERED="1"

echo "✓ Environment variables configured"
```

### Step 10: Configure for Streamlit

```bash
# Set the port for Streamlit
az webapp config appsettings set \
  --name $WEBAPP_NAME \
  --resource-group $RESOURCE_GROUP \
  --settings WEBSITES_PORT=8501

# Restart the app
az webapp restart --name $WEBAPP_NAME --resource-group $RESOURCE_GROUP

echo "✓ App configured and restarted"
```

---

## 🔄 CI/CD with GitHub Actions

### Step 11: Set Up Automated Deployment

1. **Create Azure Service Principal**

```bash
# Create service principal for GitHub Actions
az ad sp create-for-rbac \
  --name "emotion-chatbot-github" \
  --role contributor \
  --scopes /subscriptions/$(az account show --query id -o tsv)/resourceGroups/$RESOURCE_GROUP \
  --sdk-auth

# Save the JSON output - you'll need it for GitHub Secrets
```

2. **Add GitHub Secrets**

Go to your GitHub repo → Settings → Secrets and variables → Actions → New repository secret

Add these secrets:
- `AZURE_CREDENTIALS`: The JSON output from step above
- `ACR_USERNAME`: From `az acr credential show --name $ACR_NAME`
- `ACR_PASSWORD`: From `az acr credential show --name $ACR_NAME`
- `AZURE_WEBAPP_NAME`: Your webapp name (e.g., `emotion-chatbot-app`)

3. **Push to trigger deployment**

```bash
git add .
git commit -m "Deploy to Azure"
git push origin main
```

---

## 📊 Monitoring & Logging

### Azure Blob Storage for Analytics (Optional)

```bash
# Create storage account
STORAGE_NAME="emotionchatbotstorage"  # Must be globally unique

az storage account create \
  --name $STORAGE_NAME \
  --resource-group $RESOURCE_GROUP \
  --sku Standard_LRS \
  --location $LOCATION

# Get connection string
az storage account show-connection-string \
  --name $STORAGE_NAME \
  --resource-group $RESOURCE_GROUP \
  --query connectionString -o tsv

# Add to app settings
az webapp config appsettings set \
  --name $WEBAPP_NAME \
  --resource-group $RESOURCE_GROUP \
  --settings AZURE_STORAGE_CONNECTION_STRING="your-connection-string"
```

### View Logs

```bash
# Stream live logs
az webapp log tail --name $WEBAPP_NAME --resource-group $RESOURCE_GROUP

# Enable container logging
az webapp log config \
  --name $WEBAPP_NAME \
  --resource-group $RESOURCE_GROUP \
  --docker-container-logging filesystem
```

---

## 🔧 Troubleshooting

### Common Issues

**1. App not starting**
```bash
# Check container logs
az webapp log tail --name $WEBAPP_NAME --resource-group $RESOURCE_GROUP

# Restart app
az webapp restart --name $WEBAPP_NAME --resource-group $RESOURCE_GROUP
```

**2. Model not loading**
- Ensure the `models/` directory is included in the Docker image
- Check if model files are not in `.dockerignore`

**3. Azure OpenAI not working**
```bash
# Verify environment variables
az webapp config appsettings list \
  --name $WEBAPP_NAME \
  --resource-group $RESOURCE_GROUP
```

**4. Container fails to pull**
```bash
# Re-configure ACR authentication
az webapp config container set \
  --name $WEBAPP_NAME \
  --resource-group $RESOURCE_GROUP \
  --docker-registry-server-url https://$ACR_NAME.azurecr.io \
  --docker-registry-server-user $(az acr credential show --name $ACR_NAME --query username -o tsv) \
  --docker-registry-server-password $(az acr credential show --name $ACR_NAME --query "passwords[0].value" -o tsv)
```

---

## 💰 Cost Optimization

### Estimated Monthly Costs (Student/Basic Tier)

| Service | SKU | Est. Cost/Month |
|---------|-----|-----------------|
| App Service | B1 | ~$13 |
| Container Registry | Basic | ~$5 |
| Azure OpenAI | S0 | ~$0.50/1K tokens |
| Blob Storage | Standard | ~$2 |
| **Total** | | **~$20-30** |

### Tips to Reduce Costs

1. **Stop the App when not in use**
   ```bash
   az webapp stop --name $WEBAPP_NAME --resource-group $RESOURCE_GROUP
   ```

2. **Use F1 (Free) tier for testing**
   ```bash
   az appservice plan update --name emotion-chatbot-plan --sku F1
   ```

3. **Delete resources when done**
   ```bash
   az group delete --name $RESOURCE_GROUP --yes --no-wait
   ```

---

## ✅ Verification Checklist

After deployment, verify:

- [ ] App is accessible at `https://your-app.azurewebsites.net`
- [ ] Chat interface loads correctly
- [ ] Emotion detection works (type "I'm so happy!")
- [ ] AI responses are generated (check for Azure OpenAI responses)
- [ ] Analytics dashboard shows data
- [ ] Logs are visible in Azure Portal

---

## 📚 Additional Resources

- [Azure App Service Documentation](https://docs.microsoft.com/azure/app-service/)
- [Azure OpenAI Documentation](https://docs.microsoft.com/azure/cognitive-services/openai/)
- [Streamlit Deployment Guide](https://docs.streamlit.io/deploy)
- [Docker Best Practices](https://docs.docker.com/develop/develop-images/dockerfile_best-practices/)

---

## 🎓 For PFE Report

This deployment demonstrates:

1. **Cloud Architecture**: Microservices deployment on Azure
2. **ML Ops**: Containerized ML model deployment
3. **CI/CD**: Automated deployment with GitHub Actions
4. **LLM Integration**: Azure OpenAI for production AI services
5. **Monitoring**: Cloud-native logging and analytics

---

**Deployed by**: [Your Name]  
**Date**: [Deployment Date]  
**URL**: https://your-app.azurewebsites.net
  --size Standard_NC6s_v3 \
  --admin-username azureuser \
  --generate-ssh-keys

# SSH into VM and install Ollama
curl -fsSL https://ollama.com/install.sh | sh
ollama pull llama3.2

# Then run the Streamlit app
```

**Cost Warning:** GPU VMs cost $200-500+/month!

---

## File Structure for Deployment

```
emotion-chatbot/
├── streamlit_app.py          # Main app
├── emotion_chatbot.py        # Chatbot logic
├── cloud_llm_integration.py  # Azure OpenAI integration
├── utils.py                  # Utilities
├── models/                   # Trained model files
│   ├── emotion_model.pt
│   ├── tokenizer/
│   └── label_encoder.pkl
├── requirements_azure.txt    # Azure dependencies
├── startup.sh               # Startup script
└── .azure/config            # Azure config
```

---

## Troubleshooting

### App not starting?
Check logs:
```bash
az webapp log tail --name emotion-chatbot-app --resource-group emotion-chatbot-rg
```

### Model not loading?
Ensure `models/` folder is included in deployment with all files:
- emotion_model.pt
- tokenizer/ folder
- label_encoder.pkl

### Slow responses?
- Upgrade to B2/B3 tier for more CPU
- The model runs on CPU in Azure (no GPU)
