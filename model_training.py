"""
Emotion Detection Model Training Script
Using DistilBERT for Multi-Label Emotion Classification
"""

import os
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from transformers import (
    AutoTokenizer,
    AutoModel,
    get_linear_schedule_with_warmup
)
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    classification_report
)
from sklearn.utils.class_weight import compute_class_weight
from tqdm import tqdm
import random
import warnings
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')

from utils import (
    load_all_data,
    create_label_encoder,
    create_data_loaders,
    save_model_artifacts,
    SIMPLE_EMOTION_LABELS,
    compute_class_weights
)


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
        # hidden_states: (batch, seq_len, hidden_size)
        # attention_mask: (batch, seq_len)
        
        attention_scores = self.attention(hidden_states).squeeze(-1)  # (batch, seq_len)
        
        # Mask padding tokens
        attention_scores = attention_scores.masked_fill(
            attention_mask == 0, float('-inf')
        )
        
        attention_weights = torch.softmax(attention_scores, dim=-1)  # (batch, seq_len)
        
        # Weighted sum
        pooled = torch.bmm(
            attention_weights.unsqueeze(1), hidden_states
        ).squeeze(1)  # (batch, hidden_size)
        
        return pooled


class EmotionClassifier(nn.Module):
    """
    Multi-label emotion classifier using transformer encoder.
    Architecture:
    - Transformer encoder (DistilBERT or RoBERTa)
    - Multi-head attention pooling + CLS token fusion
    - Enhanced classification head with residual connections
    - Sigmoid activation (applied via BCEWithLogitsLoss)
    """
    
    def __init__(self, model_name: str, num_labels: int, dropout: float = 0.2):
        super(EmotionClassifier, self).__init__()
        
        self.encoder = AutoModel.from_pretrained(model_name)
        self.hidden_size = self.encoder.config.hidden_size
        
        # Attention pooling for better sequence representation
        self.attention_pooling = AttentionPooling(self.hidden_size)
        
        # Combine CLS token and attention pooled representation
        combined_size = self.hidden_size * 2
        
        # Enhanced classification head with layer normalization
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
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize classifier weights with Xavier uniform."""
        for module in [self.pre_classifier, self.classifier]:
            for layer in module:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)
    
    def forward(self, input_ids, attention_mask):
        # Get transformer outputs
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        hidden_states = outputs.last_hidden_state
        
        # CLS token representation
        cls_output = hidden_states[:, 0, :]
        
        # Attention pooled representation
        attn_output = self.attention_pooling(hidden_states, attention_mask)
        
        # Combine both representations
        pooled_output = torch.cat([cls_output, attn_output], dim=-1)
        
        # Classification
        features = self.pre_classifier(pooled_output)
        logits = self.classifier(features)
        
        return logits


def compute_metrics(preds: np.ndarray, labels: np.ndarray, threshold: float = 0.5):
    """
    Compute evaluation metrics for multi-label classification.
    """
    # Apply threshold to get binary predictions
    binary_preds = (preds > threshold).astype(int)
    
    # Accuracy (exact match)
    accuracy = accuracy_score(labels, binary_preds)
    
    # F1 scores
    micro_f1 = f1_score(labels, binary_preds, average='micro', zero_division=0)
    macro_f1 = f1_score(labels, binary_preds, average='macro', zero_division=0)
    weighted_f1 = f1_score(labels, binary_preds, average='weighted', zero_division=0)
    
    # ROC AUC (only for columns with both classes)
    try:
        # Check which columns have both positive and negative samples
        valid_cols = []
        for i in range(labels.shape[1]):
            if len(np.unique(labels[:, i])) > 1:
                valid_cols.append(i)
        
        if valid_cols:
            roc_auc = roc_auc_score(
                labels[:, valid_cols],
                preds[:, valid_cols],
                average='macro'
            )
        else:
            roc_auc = 0.0
    except ValueError:
        roc_auc = 0.0
    
    return {
        'accuracy': accuracy,
        'micro_f1': micro_f1,
        'macro_f1': macro_f1,
        'weighted_f1': weighted_f1,
        'roc_auc': roc_auc
    }


def train_epoch(model, train_loader, optimizer, scheduler, criterion, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    progress_bar = tqdm(train_loader, desc="Training")
    
    for batch in progress_bar:
        # Move batch to device
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        
        # Forward pass
        optimizer.zero_grad()
        logits = model(input_ids, attention_mask)
        
        # Compute loss
        loss = criterion(logits, labels)
        
        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        
        # Track metrics
        total_loss += loss.item()
        
        # Store predictions and labels
        preds = torch.sigmoid(logits).detach().cpu().numpy()
        all_preds.append(preds)
        all_labels.append(labels.cpu().numpy())
        
        progress_bar.set_postfix({'loss': loss.item()})
    
    # Compute epoch metrics
    all_preds = np.vstack(all_preds)
    all_labels = np.vstack(all_labels)
    metrics = compute_metrics(all_preds, all_labels)
    metrics['loss'] = total_loss / len(train_loader)
    
    return metrics


def evaluate(model, data_loader, criterion, device):
    """Evaluate the model."""
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Evaluating"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)
            
            total_loss += loss.item()
            
            preds = torch.sigmoid(logits).cpu().numpy()
            all_preds.append(preds)
            all_labels.append(labels.cpu().numpy())
    
    all_preds = np.vstack(all_preds)
    all_labels = np.vstack(all_labels)
    metrics = compute_metrics(all_preds, all_labels)
    metrics['loss'] = total_loss / len(data_loader)
    
    return metrics, all_preds, all_labels


def print_metrics(metrics: dict, prefix: str = ""):
    """Print metrics in a formatted way."""
    print(f"\n{prefix} Metrics:")
    print(f"  Loss: {metrics['loss']:.4f}")
    print(f"  Accuracy: {metrics['accuracy']:.4f}")
    print(f"  Micro F1: {metrics['micro_f1']:.4f}")
    print(f"  Macro F1: {metrics['macro_f1']:.4f}")
    print(f"  Weighted F1: {metrics['weighted_f1']:.4f}")
    print(f"  ROC AUC: {metrics['roc_auc']:.4f}")


def plot_training_history(history: dict, output_dir: str):
    """Plot and save training metrics graphs."""
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Training Metrics Over Epochs', fontsize=16, fontweight='bold')
    
    # Plot 1: Loss
    ax = axes[0, 0]
    ax.plot(epochs, history['train_loss'], 'b-', label='Train', linewidth=2, marker='o', markersize=4)
    ax.plot(epochs, history['val_loss'], 'r-', label='Validation', linewidth=2, marker='s', markersize=4)
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('Loss', fontsize=11)
    ax.set_title('Loss', fontsize=13, fontweight='bold')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Accuracy
    ax = axes[0, 1]
    ax.plot(epochs, history['train_accuracy'], 'b-', label='Train', linewidth=2, marker='o', markersize=4)
    ax.plot(epochs, history['val_accuracy'], 'r-', label='Validation', linewidth=2, marker='s', markersize=4)
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('Accuracy', fontsize=11)
    ax.set_title('Accuracy', fontsize=13, fontweight='bold')
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Macro F1
    ax = axes[0, 2]
    ax.plot(epochs, history['train_macro_f1'], 'b-', label='Train', linewidth=2, marker='o', markersize=4)
    ax.plot(epochs, history['val_macro_f1'], 'r-', label='Validation', linewidth=2, marker='s', markersize=4)
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('Macro F1', fontsize=11)
    ax.set_title('Macro F1 Score', fontsize=13, fontweight='bold')
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Weighted F1
    ax = axes[1, 0]
    ax.plot(epochs, history['train_weighted_f1'], 'b-', label='Train', linewidth=2, marker='o', markersize=4)
    ax.plot(epochs, history['val_weighted_f1'], 'r-', label='Validation', linewidth=2, marker='s', markersize=4)
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('Weighted F1', fontsize=11)
    ax.set_title('Weighted F1 Score', fontsize=13, fontweight='bold')
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    
    # Plot 5: ROC AUC
    ax = axes[1, 1]
    ax.plot(epochs, history['train_roc_auc'], 'b-', label='Train', linewidth=2, marker='o', markersize=4)
    ax.plot(epochs, history['val_roc_auc'], 'r-', label='Validation', linewidth=2, marker='s', markersize=4)
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('ROC AUC', fontsize=11)
    ax.set_title('ROC AUC Score', fontsize=13, fontweight='bold')
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    
    # Plot 6: Learning curves summary (combined)
    ax = axes[1, 2]
    ax.plot(epochs, history['val_macro_f1'], 'g-', label='Val Macro F1', linewidth=2, marker='o', markersize=4)
    ax.plot(epochs, history['val_roc_auc'], 'm-', label='Val ROC AUC', linewidth=2, marker='s', markersize=4)
    ax.plot(epochs, history['val_accuracy'], 'c-', label='Val Accuracy', linewidth=2, marker='^', markersize=4)
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('Score', fontsize=11)
    ax.set_title('Validation Metrics Summary', fontsize=13, fontweight='bold')
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    # Save figure
    plot_path = os.path.join(output_dir, 'training_metrics.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nTraining plots saved to: {plot_path}")
    
    return plot_path


def main(args):
    """Main training function."""
    print("=" * 60)
    print("Emotion Detection Model Training")
    print("=" * 60)
    
    # Set device with detailed GPU info
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"\n✓ GPU Available: {torch.cuda.get_device_name(0)}")
        print(f"  CUDA Version: {torch.version.cuda}")
        print(f"  GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        device = torch.device('cpu')
        print(f"\n⚠ No GPU detected - Using CPU (training will be slower)")
        print("  To enable GPU, install PyTorch with CUDA support:")
        print("  pip install torch --index-url https://download.pytorch.org/whl/cu121")
    print(f"\nUsing device: {device}")
    
    # Load data
    print("\n1. Loading data...")
    train_df, val_df, test_df = load_all_data(args.data_dir)
    
    # Get all unique emotions from the data
    all_emotions = set()
    for df in [train_df, val_df, test_df]:
        for emotions in df['emotions']:
            all_emotions.update(emotions)
    emotion_labels = sorted(list(all_emotions))
    print(f"Found {len(emotion_labels)} emotion labels: {emotion_labels}")
    
    # Create label encoder
    mlb = create_label_encoder(emotion_labels)
    
    # Load tokenizer
    print(f"\n2. Loading tokenizer: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    
    # Create data loaders
    print("\n3. Creating data loaders...")
    train_loader, val_loader, test_loader = create_data_loaders(
        train_df, val_df, test_df,
        tokenizer, mlb,
        batch_size=args.batch_size,
        max_length=args.max_length
    )
    
    # Create model
    print(f"\n4. Initializing model...")
    model = EmotionClassifier(
        model_name=args.model_name,
        num_labels=len(emotion_labels),
        dropout=args.dropout
    )
    model.to(device)
    
    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Total parameters: {total_params:,}")
    print(f"   Trainable parameters: {trainable_params:,}")
    
    # Compute class weights for imbalanced data
    print("\nComputing class weights for imbalanced labels...")
    class_weights = compute_class_weights(train_df, emotion_labels)
    pos_weight = torch.tensor(class_weights, dtype=torch.float32).to(device)
    print(f"   Class weights: {dict(zip(emotion_labels, [f'{w:.2f}' for w in class_weights]))}")
    
    # Loss function with class weights and label smoothing
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    
    # Optimizer with layer-wise learning rate decay
    no_decay = ['bias', 'LayerNorm.weight', 'layer_norm.weight']
    optimizer_grouped_parameters = [
        {
            'params': [p for n, p in model.encoder.named_parameters() 
                       if not any(nd in n for nd in no_decay)],
            'weight_decay': args.weight_decay,
            'lr': args.learning_rate * 0.1  # Lower LR for encoder
        },
        {
            'params': [p for n, p in model.encoder.named_parameters() 
                       if any(nd in n for nd in no_decay)],
            'weight_decay': 0.0,
            'lr': args.learning_rate * 0.1
        },
        {
            'params': [p for n, p in model.named_parameters() 
                       if 'encoder' not in n and not any(nd in n for nd in no_decay)],
            'weight_decay': args.weight_decay,
            'lr': args.learning_rate  # Higher LR for classifier
        },
        {
            'params': [p for n, p in model.named_parameters() 
                       if 'encoder' not in n and any(nd in n for nd in no_decay)],
            'weight_decay': 0.0,
            'lr': args.learning_rate
        }
    ]
    
    optimizer = AdamW(
        optimizer_grouped_parameters,
        lr=args.learning_rate,
        eps=1e-8
    )
    
    # Learning rate scheduler
    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(total_steps * 0.1)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )
    
    # Training loop with history tracking
    print(f"\n5. Starting training for {args.epochs} epochs...")
    best_val_f1 = 0
    best_model_state = None
    
    # History for plotting
    history = {
        'train_loss': [], 'val_loss': [],
        'train_accuracy': [], 'val_accuracy': [],
        'train_macro_f1': [], 'val_macro_f1': [],
        'train_weighted_f1': [], 'val_weighted_f1': [],
        'train_roc_auc': [], 'val_roc_auc': []
    }
    
    for epoch in range(args.epochs):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch + 1}/{args.epochs}")
        print('='*60)
        
        # Train
        train_metrics = train_epoch(
            model, train_loader, optimizer, scheduler, criterion, device
        )
        print_metrics(train_metrics, "Training")
        
        # Validate
        val_metrics, _, _ = evaluate(model, val_loader, criterion, device)
        print_metrics(val_metrics, "Validation")
        
        # Record history
        history['train_loss'].append(train_metrics['loss'])
        history['val_loss'].append(val_metrics['loss'])
        history['train_accuracy'].append(train_metrics['accuracy'])
        history['val_accuracy'].append(val_metrics['accuracy'])
        history['train_macro_f1'].append(train_metrics['macro_f1'])
        history['val_macro_f1'].append(val_metrics['macro_f1'])
        history['train_weighted_f1'].append(train_metrics['weighted_f1'])
        history['val_weighted_f1'].append(val_metrics['weighted_f1'])
        history['train_roc_auc'].append(train_metrics['roc_auc'])
        history['val_roc_auc'].append(val_metrics['roc_auc'])
        
        # Save best model
        if val_metrics['macro_f1'] > best_val_f1:
            best_val_f1 = val_metrics['macro_f1']
            best_model_state = model.state_dict().copy()
            print(f"\n*** New best model! Macro F1: {best_val_f1:.4f} ***")
    
    # Load best model for final evaluation
    print("\n" + "=" * 60)
    print("Final Evaluation on Test Set")
    print("=" * 60)
    
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    test_metrics, test_preds, test_labels = evaluate(
        model, test_loader, criterion, device
    )
    print_metrics(test_metrics, "Test")
    
    # Print per-class metrics
    print("\nPer-class Classification Report:")
    binary_preds = (test_preds > 0.5).astype(int)
    print(classification_report(
        test_labels, binary_preds,
        target_names=emotion_labels,
        zero_division=0
    ))
    
    # Save model artifacts
    print(f"\n6. Saving model artifacts to {args.output_dir}...")
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Save complete model state
    torch.save({
        'model_state_dict': model.state_dict(),
        'model_config': {
            'model_name': args.model_name,
            'num_labels': len(emotion_labels),
            'dropout': args.dropout
        },
        'emotion_labels': emotion_labels,
        'best_val_f1': best_val_f1,
        'test_metrics': test_metrics
    }, os.path.join(args.output_dir, 'emotion_model.pt'))
    
    # Save tokenizer
    tokenizer.save_pretrained(os.path.join(args.output_dir, 'tokenizer'))
    
    # Save label encoder
    import pickle
    with open(os.path.join(args.output_dir, 'label_encoder.pkl'), 'wb') as f:
        pickle.dump(mlb, f)
    
    # Save config
    import json
    config = {
        'model_name': args.model_name,
        'num_labels': len(emotion_labels),
        'emotion_labels': emotion_labels,
        'max_length': args.max_length,
        'threshold': 0.5
    }
    with open(os.path.join(args.output_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)
    
    # Plot and save training history graphs
    print("\n7. Generating training plots...")
    plot_training_history(history, args.output_dir)
    
    # Save training history as JSON
    with open(os.path.join(args.output_dir, 'training_history.json'), 'w') as f:
        json.dump(history, f, indent=2)
    
    print("\nTraining complete!")
    print(f"Model saved to: {args.output_dir}")
    print(f"Best Validation Macro F1: {best_val_f1:.4f}")
    print(f"Test Macro F1: {test_metrics['macro_f1']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Emotion Detection Model")
    
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data",
        help="Directory containing train.txt, val.txt, test.txt"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="models",
        help="Directory to save model artifacts"
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="distilbert-base-uncased",
        help="Pretrained model name (distilbert-base-uncased or roberta-base)"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=8,
        help="Number of training epochs (increased for better convergence)"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Training batch size (larger for better gradient estimates)"
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=3e-5,
        help="Learning rate (slightly higher for classifier head)"
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=128,
        help="Maximum sequence length"
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.2,
        help="Dropout rate (reduced for better gradient flow)"
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=0.01,
        help="Weight decay for optimizer"
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=2,
        help="Number of gradient accumulation steps"
    )
    parser.add_argument(
        "--warmup_ratio",
        type=float,
        default=0.1,
        help="Warmup ratio for learning rate scheduler"
    )
    
    args = parser.parse_args()
    main(args)
