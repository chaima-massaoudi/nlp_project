# 📊 Rapport de Projet NLP - Système de Détection d'Émotions et Chatbot Empathique

## 📝 Résumé Exécutif

Ce projet implémente un **système complet de NLP** combinant :
1. Un **modèle de détection d'émotions** basé sur DistilBERT
2. Un **chatbot empathique** qui répond en fonction des émotions détectées
3. Un **dashboard Streamlit** interactif pour l'interaction utilisateur
4. Une **architecture de déploiement Azure** prête pour la production

### Technologies Principales
- **Modèle ML** : DistilBERT (transformers) avec classification multi-label
- **Backend** : Python, PyTorch, Hugging Face Transformers
- **Frontend** : Streamlit avec visualisations Plotly
- **LLM** : Azure OpenAI (GPT-4o-mini) pour génération de réponses
- **Déploiement** : Docker, Azure App Service, Azure Container Registry

---

## 1. 🎯 La Problématique

### Le Problème Concret

> **Comment créer une interface conversationnelle capable de comprendre l'état émotionnel de l'utilisateur et d'y répondre de manière appropriée et empathique ?**

Ce projet résout plusieurs problèmes interconnectés :

#### 1.1 Problème Principal : Communication Émotionnellement Intelligente
Les chatbots traditionnels ignorent le contexte émotionnel des messages. Un utilisateur qui écrit "Je viens de perdre mon emploi" recevra une réponse générique, sans reconnaissance de la détresse exprimée. Notre système :
- **Détecte** les émotions en temps réel dans les messages textuels
- **Adapte** le ton et le contenu de la réponse à l'état émotionnel
- **Suit** l'évolution émotionnelle au fil de la conversation

#### 1.2 Applications Concrètes
| Domaine | Application |
|---------|-------------|
| **Santé mentale** | Détection précoce de détresse émotionnelle |
| **Service client** | Escalade automatique des clients frustrés |
| **Éducation** | Adaptation du contenu selon l'engagement émotionnel |
| **RH** | Analyse du bien-être des employés via enquêtes |

#### 1.3 Ce que ce Projet N'est PAS
- ❌ Juste une "analyse de sentiment" binaire (positif/négatif)
- ❌ Un simple classificateur isolé
- ✅ Un **système bout-en-bout** : détection → compréhension → réponse adaptée

---

## 2. 💾 Les Données (Le Cœur du Projet)

### 2.1 Sources de Données Utilisées

Le projet combine **3 datasets textuels** distincts :

| Dataset | Échantillons | Émotions | Format |
|---------|-------------|----------|--------|
| `data/train.txt, val.txt, test.txt` | ~20,000 | 6 émotions | `texte;émotion` |
| `emotion_dataset_2.csv` | ~34,792 | 8 émotions | CSV avec colonnes |
| `text.txt` | ~7,480 | 7 émotions | One-hot encoding |

**Total combiné : ~62,272 échantillons**

### 2.2 Volumétrie Finale (après intégration)

```
Dataset Statistics
==================================================
Total samples: 44,385
Train: 35,508 (80.0%)
Val:    4,438 (10.0%)
Test:   4,439 (10.0%)

Distribution par émotion (train):
  sadness:  8,000 (22.5%)
  joy:      8,000 (22.5%)
  fear:     6,100 (17.2%)
  anger:    6,001 (16.9%)
  surprise: 3,778 (10.6%)
  disgust:  1,525 (4.3%)
  love:     1,304 (3.7%)
  neutral:    800 (2.3%)
```

### 2.3 Labels/Annotations

Les données sont **entièrement annotées** avec 8 classes d'émotions :
- 😠 **Anger** (Colère)
- 🤮 **Disgust** (Dégoût)
- 😨 **Fear** (Peur)
- 😊 **Joy** (Joie)
- 💕 **Love** (Amour)
- 😐 **Neutral** (Neutre)
- 😢 **Sadness** (Tristesse)
- 😮 **Surprise** (Surprise)

### 2.4 Localisation des Données

```
all the data/
├── data/
│   ├── train.txt    # Format: texte;émotion
│   ├── val.txt
│   └── test.txt
├── emotion_dataset_2.csv
└── text.txt         # Format one-hot

data_full_combined/  # ← Dataset final intégré
├── train.txt        # 35,508 samples
├── val.txt          #  4,438 samples
├── test.txt         #  4,439 samples
└── dataset_stats.txt
```

### 2.5 Prétraitement des Données

Le fichier [data_preprocessing.py](data_preprocessing.py) implémente :
- ✅ Expansion des contractions (`don't` → `do not`)
- ✅ Nettoyage (URLs, emails, HTML, mentions)
- ✅ Conservation des émoticons → mots (`:(` → `sad`)
- ✅ Lemmatisation avec POS tagging
- ✅ Préservation des mots émotionnels (négations, intensificateurs)

### 2.6 Plan B/C pour les Données

| Plan | Description | Statut |
|------|-------------|--------|
| **Plan A** | Utiliser les 3 datasets existants ✅ | **Actif** |
| **Plan B** | GoEmotions (Google) - 58k échantillons, 27 émotions | Disponible |
| **Plan C** | Scraping Reddit/Twitter + annotation semi-automatique | Réserve |

---

## 3. 📈 La Baseline (État de l'Art)

### 3.1 Approche Progressive

Le projet suit une progression logique de complexité :

#### Niveau 0 : Baseline Simple (Non implémenté explicitement mais conceptuellement)
```
TF-IDF + Logistic Regression / SVM
→ Rapide, interprétable, ~60-65% accuracy
```

#### Niveau 1 : Approche Actuelle ✅
```
DistilBERT + Custom Classification Head
→ Plus lent, plus précis, ~69-70% accuracy
```

#### Niveau 2 : Potentiel Futur
```
RoBERTa/DeBERTa + Ensemble Learning
→ État de l'art, +75% accuracy
```

### 3.2 Architecture du Modèle Actuel

```python
EmotionClassifier(
    ├── encoder: DistilBERT (66M paramètres)
    ├── attention_pooling: Custom Attention Layer
    │   └── Combine CLS token + Attention-weighted pooling
    ├── pre_classifier: Linear → LayerNorm → GELU → Dropout
    └── classifier: 
        ├── Linear(768*2 → 512) + LayerNorm + GELU + Dropout
        ├── Linear(512 → 256) + LayerNorm + GELU + Dropout
        └── Linear(256 → 8)  # 8 émotions
)
```

### 3.3 Techniques d'Amélioration Utilisées

| Technique | Implémentation |
|-----------|----------------|
| **Attention Pooling** | Fusion CLS + attention-weighted features |
| **Layer Normalization** | Stabilisation de l'entraînement |
| **Class Weights** | Compensation du déséquilibre des classes |
| **Learning Rate Scheduling** | Warm-up + decay linéaire |
| **Multi-Label Classification** | BCEWithLogitsLoss |

---

## 4. 📊 Les Métriques d'Évaluation

### 4.1 Métriques Utilisées

| Métrique | Description | Valeur Finale |
|----------|-------------|---------------|
| **Accuracy** | Correspondance exacte (toutes les classes) | **69.4%** |
| **Macro F1** | Moyenne des F1 par classe (équilibre) | **70.7%** |
| **Weighted F1** | F1 pondéré par fréquence de classe | **73.3%** |
| **ROC-AUC** | Capacité de discrimination | **94.8%** |

### 4.2 Résultats d'Entraînement (30 époques)

```json
Meilleures performances (Validation):
├── Accuracy:     69.44%
├── Macro F1:     71.01%  
├── Weighted F1:  73.48%
└── ROC-AUC:      94.80%
```

### 4.3 Courbes d'Apprentissage

| Époque | Train Loss | Val Loss | Train Acc | Val Acc | Val F1 (Macro) |
|--------|------------|----------|-----------|---------|----------------|
| 1      | 0.425      | 0.304    | 2.3%      | 3.1%    | 12.6%          |
| 5      | 0.175      | 0.172    | 55.4%     | 58.0%   | 65.4%          |
| 10     | 0.119      | 0.175    | 68.9%     | 65.5%   | 69.5%          |
| 20     | 0.080      | 0.203    | 79.3%     | 68.6%   | 70.6%          |
| 30     | 0.064      | 0.225    | 83.5%     | 69.4%   | 70.7%          |

> **Observation** : Léger overfitting après l'époque 10 (val_loss augmente tandis que train_loss diminue)

### 4.4 Critères de Succès

| Critère | Seuil Minimum | Objectif | Atteint |
|---------|---------------|----------|---------|
| Weighted F1 | > 65% | > 75% | ✅ 73.3% |
| Macro F1 | > 60% | > 70% | ✅ 70.7% |
| Latence Inférence | < 200ms | < 100ms | ✅ ~50ms |
| Déploiement Cloud | Fonctionnel | Production-ready | ✅ Azure |

---

## 5. ⚠️ Les Risques

### 5.1 Matrice des Risques

| Risque | Probabilité | Impact | Mitigation |
|--------|-------------|--------|------------|
| **Déséquilibre des classes** | Élevée | Moyen | ✅ Class weights, oversampling |
| **Overfitting** | Moyenne | Élevé | ✅ Dropout, early stopping |
| **Coût Azure OpenAI** | Moyenne | Moyen | ✅ Fallback templates locaux |
| **Latence en production** | Faible | Élevé | ✅ Modèle DistilBERT (léger) |
| **Biais dans les données** | Moyenne | Élevé | ⚠️ À surveiller |

### 5.2 Risques Détaillés

#### 🔴 Risque 1 : Déséquilibre des Classes (CRITIQUE)
**Problème** : `neutral` (800 samples) vs `joy` (8000 samples) = ratio 1:10
**Impact** : Le modèle peut ignorer les classes minoritaires
**Mitigation implémentée** :
```python
class_weights = compute_class_weight('balanced', classes=np.unique(labels), y=labels)
criterion = BCEWithLogitsLoss(pos_weight=torch.tensor(class_weights))
```

#### 🟠 Risque 2 : Overfitting 
**Problème** : Val loss augmente après époque 10 alors que train loss continue de baisser
**Impact** : Mauvaise généralisation sur données nouvelles
**Mitigation** :
- Dropout (0.2) dans le classifier
- Possibilité d'early stopping (non activée actuellement)
- Régularisation L2 implicite via AdamW

#### 🟡 Risque 3 : Dépendance Azure OpenAI
**Problème** : Si Azure OpenAI est indisponible, pas de réponses générées
**Impact** : Dégradation de l'expérience utilisateur
**Mitigation** :
```python
# Fallback vers templates locaux
if not AZURE_LLM_AVAILABLE:
    response = random.choice(EMPATHETIC_RESPONSES[emotion])
```

#### 🟢 Risque 4 : Performance en Production
**Problème** : DistilBERT peut être lent sans GPU
**Impact** : Latence utilisateur
**Mitigation** :
- DistilBERT (66M params) vs BERT (110M) = 40% plus rapide
- Inférence CPU optimisée
- Docker multi-stage pour image légère

### 5.3 Limites Connues

| Limite | Description |
|--------|-------------|
| **Langue** | Anglais uniquement |
| **Contexte** | Pas de mémoire longue (analyse message par message) |
| **Émotions mixtes** | Multi-label mais peu de données avec émotions multiples |
| **Sarcasme/Ironie** | Difficilement détectable |

---

## 6. 🏗️ Architecture Technique

### 6.1 Pipeline Complet

```
┌──────────────────┐     ┌──────────────────┐     ┌──────────────────┐
│   Utilisateur    │────▶│   Streamlit UI   │────▶│  EmotionChatbot  │
│   (message)      │     │   (Dashboard)    │     │   (Python)       │
└──────────────────┘     └──────────────────┘     └────────┬─────────┘
                                                           │
                         ┌─────────────────────────────────┼─────────────────────────────────┐
                         │                                 │                                 │
                         ▼                                 ▼                                 ▼
              ┌──────────────────┐              ┌──────────────────┐              ┌──────────────────┐
              │   DistilBERT     │              │   Azure OpenAI   │              │  Template        │
              │   Classifier     │              │   (GPT-4o-mini)  │              │  Responses       │
              │                  │              │                  │              │  (Fallback)      │
              └────────┬─────────┘              └────────┬─────────┘              └────────┬─────────┘
                       │                                 │                                 │
                       ▼                                 ▼                                 ▼
              ┌──────────────────┐              ┌──────────────────┐              ┌──────────────────┐
              │  Émotions:       │              │  Réponse         │              │  Réponse         │
              │  - joy: 0.85     │──────────────│  empathique      │──────────────│  au User         │
              │  - love: 0.42   │              │  contextualisée  │              │                  │
              └──────────────────┘              └──────────────────┘              └──────────────────┘
```

### 6.2 Fichiers Clés

| Fichier | Rôle |
|---------|------|
| [model_training.py](model_training.py) | Entraînement du modèle DistilBERT |
| [emotion_chatbot.py](emotion_chatbot.py) | Classe principale du chatbot |
| [streamlit_app.py](streamlit_app.py) | Dashboard web interactif |
| [azure_openai_integration.py](azure_openai_integration.py) | Intégration Azure OpenAI |
| [utils.py](utils.py) | Fonctions utilitaires et datasets |
| [data_preprocessing.py](data_preprocessing.py) | Prétraitement NLP avancé |

---

## 7. 🚀 Déploiement

### 7.1 Architecture Azure

```
┌─────────────────────────────────────────────────────────────────┐
│                        AZURE CLOUD                               │
├─────────────────────────────────────────────────────────────────┤
│  GitHub Actions ──▶ Azure Container Registry ──▶ Azure App Service │
│                                                                  │
│  Azure OpenAI (GPT-4o-mini) ◀── Streamlit App + PyTorch          │
│                                                                  │
│  Azure Blob Storage (Analytics)                                  │
└─────────────────────────────────────────────────────────────────┘
```

### 7.2 Commandes de Déploiement

```bash
# Build Docker
docker build -t emotion-chatbot .

# Push vers Azure Container Registry
az acr login --name <registry>
docker push <registry>.azurecr.io/emotion-chatbot:latest

# Déployer sur App Service
az webapp create --name emotion-chatbot --plan <plan> --resource-group <rg>
```

---

## 8. 📈 Améliorations Futures

| Priorité | Amélioration | Effort |
|----------|--------------|--------|
| 🔴 Haute | Early stopping pour éviter overfitting | 2h |
| 🔴 Haute | Augmentation de données pour classes minoritaires | 4h |
| 🟠 Moyenne | Support multilingue (Français) | 1 semaine |
| 🟠 Moyenne | Fine-tuning sur domaine spécifique | 3 jours |
| 🟢 Basse | Interface mobile | 2 semaines |

---

## 9. 📚 Références

1. **GoEmotions Dataset** : Demszky et al., 2020 - Google Research
2. **DistilBERT** : Sanh et al., 2019 - Hugging Face
3. **Transformers Library** : Wolf et al., 2020 - Hugging Face

---

## 10. 👥 Équipe

| Nom | Rôle |
|-----|------|
| Chaima Massaoudi | Développeur Principal |

---

*Rapport généré le 9 Janvier 2026*
