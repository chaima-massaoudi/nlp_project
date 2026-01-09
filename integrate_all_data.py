"""
Comprehensive Dataset Integration Script
=========================================
Integrates ALL text-based emotion datasets from 'all the data' folder:

1. data/train.txt, val.txt, test.txt - 20,000 samples (6 emotions)
2. emotion_dataset_2.csv - 34,792 samples (8 emotions including neutral, disgust)
3. text.txt - 7,480 samples (7 emotions with one-hot encoding)

Note: Image-based datasets (EmotionsDataset, Emotions Dataset, EmotionsDataset_Splitted)
      are excluded as they contain JPEG images, not text data.

Total text samples: ~62,272 samples
Target emotions: anger, disgust, fear, joy, love, neutral, sadness, surprise
"""

import os
import re
import pandas as pd
import numpy as np
from collections import Counter
from sklearn.model_selection import train_test_split


# Emotion mapping for standardization
EMOTION_MAPPING = {
    # Standard names
    'anger': 'anger',
    'angry': 'anger',
    'disgust': 'disgust', 
    'fear': 'fear',
    'joy': 'joy',
    'happy': 'joy',
    'happiness': 'joy',
    'love': 'love',
    'neutral': 'neutral',
    'nothing': 'neutral',
    'sadness': 'sadness',
    'sad': 'sadness',
    'surprise': 'surprise',
    # Map less common emotions
    'shame': 'sadness',     # Map shame → sadness (similar valence)
    'guilt': 'sadness',     # Map guilt → sadness (similar valence)
}

TARGET_EMOTIONS = ['anger', 'disgust', 'fear', 'joy', 'love', 'neutral', 'sadness', 'surprise']


def load_semicolon_delimited(file_path):
    """Load train/val/test.txt files with semicolon delimiter."""
    data = []
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            line = line.strip()
            if ';' in line:
                parts = line.rsplit(';', 1)
                if len(parts) == 2:
                    text, emotion = parts
                    text = text.strip()
                    emotion = emotion.strip().lower()
                    if text and emotion in EMOTION_MAPPING:
                        data.append({
                            'text': text,
                            'emotion': EMOTION_MAPPING[emotion]
                        })
    return pd.DataFrame(data)


def load_csv_dataset(file_path):
    """Load emotion_dataset_2.csv."""
    df = pd.read_csv(file_path)
    
    # Use Clean_Text if available, otherwise Text
    text_col = 'Clean_Text' if 'Clean_Text' in df.columns else 'Text'
    emotion_col = 'Emotion' if 'Emotion' in df.columns else 'emotion'
    
    data = []
    for _, row in df.iterrows():
        text = str(row[text_col]).strip()
        emotion = str(row[emotion_col]).strip().lower()
        
        if text and emotion in EMOTION_MAPPING:
            data.append({
                'text': text,
                'emotion': EMOTION_MAPPING[emotion]
            })
    
    return pd.DataFrame(data)


def load_onehot_text_file(file_path):
    """
    Load text.txt with one-hot encoded emotions.
    Format: [1. 0. 0. 0. 0. 0. 0.] text here
    Mapping: [joy, fear, anger, sadness, disgust, shame, guilt]
    """
    emotion_map = {
        0: 'joy',
        1: 'fear', 
        2: 'anger',
        3: 'sadness',
        4: 'disgust',
        5: 'shame',   # Will be mapped to sadness
        6: 'guilt'    # Will be mapped to sadness
    }
    
    data = []
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            line = line.strip()
            match = re.match(r'\[(.*?)\]\s*(.*)', line)
            if match:
                vec_str = match.group(1).strip()
                text = match.group(2).strip()
                
                # Parse vector
                try:
                    values = vec_str.replace('.', '').split()
                    vec = [int(float(v)) for v in values]
                    
                    # Find emotion index
                    if 1 in vec:
                        idx = vec.index(1)
                        if idx in emotion_map:
                            raw_emotion = emotion_map[idx]
                            emotion = EMOTION_MAPPING.get(raw_emotion, raw_emotion)
                            
                            if text and emotion in TARGET_EMOTIONS:
                                data.append({
                                    'text': text,
                                    'emotion': emotion
                                })
                except (ValueError, IndexError):
                    continue
    
    return pd.DataFrame(data)


def clean_text(text):
    """Basic text cleaning."""
    if pd.isna(text):
        return ""
    text = str(text)
    # Remove extra whitespace
    text = ' '.join(text.split())
    # Remove very short texts
    if len(text) < 5:
        return ""
    return text


def integrate_all_datasets():
    """Main integration function."""
    base_dir = 'all the data'
    all_data = []
    
    print("=" * 70)
    print("COMPREHENSIVE DATASET INTEGRATION")
    print("=" * 70)
    
    # 1. Load data/ folder (train, val, test.txt)
    print("\n1. Loading data/ folder...")
    for filename in ['train.txt', 'val.txt', 'test.txt']:
        file_path = os.path.join(base_dir, 'data', filename)
        if os.path.exists(file_path):
            df = load_semicolon_delimited(file_path)
            print(f"   {filename}: {len(df)} samples")
            df['source'] = f'data_{filename}'
            all_data.append(df)
    
    # 2. Load emotion_dataset_2.csv
    print("\n2. Loading emotion_dataset_2.csv...")
    csv_path = os.path.join(base_dir, 'emotion_dataset_2.csv')
    if os.path.exists(csv_path):
        df = load_csv_dataset(csv_path)
        print(f"   emotion_dataset_2.csv: {len(df)} samples")
        df['source'] = 'emotion_dataset_2'
        all_data.append(df)
    
    # 3. Load text.txt (one-hot encoded)
    print("\n3. Loading text.txt (one-hot encoded)...")
    txt_path = os.path.join(base_dir, 'text.txt')
    if os.path.exists(txt_path):
        df = load_onehot_text_file(txt_path)
        print(f"   text.txt: {len(df)} samples")
        df['source'] = 'text_txt'
        all_data.append(df)
    
    # Combine all data
    print("\n" + "=" * 70)
    print("COMBINING DATASETS")
    print("=" * 70)
    
    combined = pd.concat(all_data, ignore_index=True)
    print(f"\nTotal samples before cleaning: {len(combined)}")
    
    # Clean texts
    combined['text'] = combined['text'].apply(clean_text)
    combined = combined[combined['text'] != '']
    print(f"Total samples after cleaning: {len(combined)}")
    
    # Remove duplicates
    original_len = len(combined)
    combined = combined.drop_duplicates(subset=['text'], keep='first')
    print(f"Total samples after deduplication: {len(combined)} (removed {original_len - len(combined)} duplicates)")
    
    # Filter to target emotions only
    combined = combined[combined['emotion'].isin(TARGET_EMOTIONS)]
    print(f"Total samples with target emotions: {len(combined)}")
    
    # Show emotion distribution
    print("\nEmotion distribution:")
    emotion_counts = combined['emotion'].value_counts()
    for emotion, count in emotion_counts.items():
        pct = count / len(combined) * 100
        print(f"   {emotion}: {count} ({pct:.1f}%)")
    
    # Show source distribution
    print("\nSource distribution:")
    for source, count in combined['source'].value_counts().items():
        print(f"   {source}: {count}")
    
    return combined


def balance_dataset(df, strategy='undersample_major', min_samples=500, max_samples=8000):
    """
    Balance the dataset to handle class imbalance.
    
    Strategies:
    - 'undersample_major': Reduce majority classes to max_samples
    - 'oversample_minor': Duplicate minority classes to min_samples  
    - 'hybrid': Both undersample major and oversample minor
    """
    print("\n" + "=" * 70)
    print(f"BALANCING DATASET (strategy: {strategy})")
    print("=" * 70)
    
    balanced_data = []
    
    for emotion in TARGET_EMOTIONS:
        emotion_df = df[df['emotion'] == emotion].copy()
        original_count = len(emotion_df)
        
        if strategy in ['undersample_major', 'hybrid']:
            if len(emotion_df) > max_samples:
                emotion_df = emotion_df.sample(n=max_samples, random_state=42)
        
        if strategy in ['oversample_minor', 'hybrid']:
            if len(emotion_df) < min_samples:
                # Oversample by repeating samples
                n_needed = min_samples - len(emotion_df)
                oversampled = emotion_df.sample(n=n_needed, replace=True, random_state=42)
                emotion_df = pd.concat([emotion_df, oversampled])
        
        balanced_data.append(emotion_df)
        print(f"   {emotion}: {original_count} → {len(emotion_df)}")
    
    balanced = pd.concat(balanced_data, ignore_index=True)
    print(f"\nTotal after balancing: {len(balanced)}")
    
    return balanced


def create_splits(df, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1):
    """Create stratified train/val/test splits."""
    print("\n" + "=" * 70)
    print("CREATING TRAIN/VAL/TEST SPLITS")
    print("=" * 70)
    
    # First split: train vs (val+test)
    train_df, temp_df = train_test_split(
        df, 
        test_size=(val_ratio + test_ratio),
        stratify=df['emotion'],
        random_state=42
    )
    
    # Second split: val vs test
    relative_test_ratio = test_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_ratio,
        stratify=temp_df['emotion'],
        random_state=42
    )
    
    print(f"   Train: {len(train_df)} samples")
    print(f"   Val:   {len(val_df)} samples")
    print(f"   Test:  {len(test_df)} samples")
    
    return train_df, val_df, test_df


def save_datasets(train_df, val_df, test_df, output_dir='data_full_combined'):
    """Save datasets in semicolon-delimited format."""
    print("\n" + "=" * 70)
    print(f"SAVING TO {output_dir}/")
    print("=" * 70)
    
    os.makedirs(output_dir, exist_ok=True)
    
    for name, df in [('train', train_df), ('val', val_df), ('test', test_df)]:
        file_path = os.path.join(output_dir, f'{name}.txt')
        with open(file_path, 'w', encoding='utf-8') as f:
            for _, row in df.iterrows():
                # Escape semicolons in text
                text = row['text'].replace(';', ',')
                f.write(f"{text};{row['emotion']}\n")
        print(f"   Saved {file_path}: {len(df)} samples")
    
    # Save statistics
    stats_path = os.path.join(output_dir, 'dataset_stats.txt')
    with open(stats_path, 'w', encoding='utf-8') as f:
        f.write("Dataset Statistics\n")
        f.write("=" * 50 + "\n\n")
        
        total = len(train_df) + len(val_df) + len(test_df)
        f.write(f"Total samples: {total}\n")
        f.write(f"Train: {len(train_df)} ({len(train_df)/total*100:.1f}%)\n")
        f.write(f"Val: {len(val_df)} ({len(val_df)/total*100:.1f}%)\n")
        f.write(f"Test: {len(test_df)} ({len(test_df)/total*100:.1f}%)\n\n")
        
        f.write("Emotion distribution (train):\n")
        for emotion, count in train_df['emotion'].value_counts().items():
            f.write(f"  {emotion}: {count}\n")
    
    print(f"   Saved {stats_path}")


def main():
    """Main execution."""
    # Step 1: Integrate all datasets
    combined = integrate_all_datasets()
    
    # Step 2: Balance dataset
    balanced = balance_dataset(
        combined, 
        strategy='hybrid',
        min_samples=1000,  # Ensure at least 1000 samples per emotion
        max_samples=10000  # Cap at 10000 to prevent major class dominance
    )
    
    # Step 3: Create splits
    train_df, val_df, test_df = create_splits(balanced)
    
    # Step 4: Save
    save_datasets(train_df, val_df, test_df)
    
    print("\n" + "=" * 70)
    print("INTEGRATION COMPLETE!")
    print("=" * 70)
    print("\nNext steps:")
    print("1. Review the data in data_full_combined/")
    print("2. Train the model with:")
    print("   python model_training.py --data_dir data_full_combined --epochs 10")


if __name__ == '__main__':
    main()
