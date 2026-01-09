"""
Enhanced Data Integration
Combines multiple datasets and adds new emotion classes
"""
import pandas as pd
import os
from sklearn.model_selection import train_test_split
import random

def load_and_combine_datasets():
    """Load all available datasets and combine them."""
    all_data = []
    
    # Dataset 1: Original data (train/val/test.txt files)
    original_dir = 'data'
    if os.path.exists(os.path.join(original_dir, 'train.txt')):
        print("Loading original dataset...")
        for split in ['train', 'val', 'test']:
            filepath = os.path.join(original_dir, f'{split}.txt')
            if os.path.exists(filepath):
                df = pd.read_csv(filepath, sep=';', names=['text', 'emotion'])
                df['source'] = 'original'
                all_data.append(df)
                print(f"  {split}: {len(df)} samples")
    
    # Dataset 2: Processed data (if different from original)
    processed_dir = 'data_processed'
    if os.path.exists(os.path.join(processed_dir, 'train.txt')):
        print("Loading processed dataset...")
        for split in ['train', 'val', 'test']:
            filepath = os.path.join(processed_dir, f'{split}.txt')
            if os.path.exists(filepath):
                df = pd.read_csv(filepath, sep=';', names=['text', 'emotion'])
                df['source'] = 'processed'
                # Skip if already loaded
                if len(all_data) > 0:
                    continue
                all_data.append(df)
    
    # Dataset 3: emotion_dataset_2.csv (new dataset with more emotions)
    emotion_dataset_path = 'Emotion-In-Text-Classifier-App-with-Streamlit-and-Python-main/emotion_dataset_2.csv'
    if os.path.exists(emotion_dataset_path):
        print("Loading emotion_dataset_2.csv...")
        df = pd.read_csv(emotion_dataset_path)
        
        # Use Clean_Text if available, else Text
        df['text'] = df['Clean_Text'].fillna(df['Text'])
        df['emotion'] = df['Emotion'].str.lower().str.strip()
        df = df[['text', 'emotion']]
        df['source'] = 'emotion_dataset_2'
        
        # Filter out empty texts
        df = df[df['text'].str.len() > 5]
        
        print(f"  Loaded: {len(df)} samples")
        print(f"  Emotions: {df['emotion'].value_counts().to_dict()}")
        
        all_data.append(df)
    
    # Combine all datasets
    if not all_data:
        print("No datasets found!")
        return None
    
    combined = pd.concat(all_data, ignore_index=True)
    print(f"\nTotal combined: {len(combined)} samples")
    
    return combined


def standardize_emotions(df):
    """
    Standardize emotion labels across datasets.
    Map similar emotions to a common set.
    """
    # Emotion mapping (expand to 8 emotions)
    emotion_map = {
        # Joy variants
        'joy': 'joy',
        'happy': 'joy',
        'happiness': 'joy',
        
        # Sadness variants
        'sadness': 'sadness',
        'sad': 'sadness',
        
        # Anger variants
        'anger': 'anger',
        'angry': 'anger',
        
        # Fear variants
        'fear': 'fear',
        'scared': 'fear',
        'anxious': 'fear',
        
        # Surprise variants
        'surprise': 'surprise',
        'surprised': 'surprise',
        
        # Love variants
        'love': 'love',
        
        # Neutral
        'neutral': 'neutral',
        
        # Disgust
        'disgust': 'disgust',
        
        # Shame (map to sadness for simplicity, or keep separate)
        'shame': 'shame'
    }
    
    df['emotion'] = df['emotion'].str.lower().str.strip()
    df['emotion'] = df['emotion'].map(emotion_map)
    
    # Remove unmapped emotions
    df = df.dropna(subset=['emotion'])
    
    print("\nStandardized emotion distribution:")
    print(df['emotion'].value_counts())
    
    return df


def balance_dataset(df, target_per_class=5000, min_samples=500):
    """
    Balance the dataset by oversampling minority classes
    and undersampling majority classes.
    """
    balanced_data = []
    emotion_counts = df['emotion'].value_counts()
    
    for emotion in emotion_counts.index:
        emotion_df = df[df['emotion'] == emotion]
        count = len(emotion_df)
        
        if count < min_samples:
            print(f"  Skipping {emotion}: only {count} samples (need {min_samples})")
            continue
        
        if count > target_per_class:
            # Undersample
            sampled = emotion_df.sample(n=target_per_class, random_state=42)
        elif count < target_per_class:
            # Oversample with replacement
            sampled = emotion_df.sample(n=target_per_class, replace=True, random_state=42)
        else:
            sampled = emotion_df
        
        balanced_data.append(sampled)
        print(f"  {emotion}: {count} -> {len(sampled)}")
    
    balanced = pd.concat(balanced_data, ignore_index=True)
    
    # Shuffle
    balanced = balanced.sample(frac=1, random_state=42).reset_index(drop=True)
    
    return balanced


def split_and_save(df, output_dir='data_combined'):
    """Split into train/val/test and save."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Get unique emotions
    emotions = sorted(df['emotion'].unique())
    print(f"\nFinal emotions: {emotions}")
    
    # Stratified split
    train_df, temp_df = train_test_split(
        df, test_size=0.2, stratify=df['emotion'], random_state=42
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.5, stratify=temp_df['emotion'], random_state=42
    )
    
    # Save
    for name, split_df in [('train', train_df), ('val', val_df), ('test', test_df)]:
        filepath = os.path.join(output_dir, f'{name}.txt')
        split_df[['text', 'emotion']].to_csv(filepath, sep=';', index=False, header=False)
        print(f"Saved {name}: {len(split_df)} samples")
    
    # Save emotion labels
    labels_path = os.path.join(output_dir, 'labels.txt')
    with open(labels_path, 'w') as f:
        for emotion in emotions:
            f.write(f"{emotion}\n")
    print(f"Saved labels: {emotions}")
    
    return emotions


def main():
    print("=" * 60)
    print("Enhanced Data Integration")
    print("=" * 60)
    
    # Load and combine
    combined = load_and_combine_datasets()
    if combined is None:
        return
    
    # Standardize emotions
    combined = standardize_emotions(combined)
    
    # Remove duplicates
    combined = combined.drop_duplicates(subset=['text'])
    print(f"\nAfter removing duplicates: {len(combined)}")
    
    # Clean text
    combined['text'] = combined['text'].str.strip()
    combined = combined[combined['text'].str.len() > 10]  # Min length
    print(f"After cleaning: {len(combined)}")
    
    # Balance dataset
    print("\nBalancing dataset...")
    balanced = balance_dataset(combined, target_per_class=5000, min_samples=500)
    print(f"\nBalanced total: {len(balanced)}")
    
    # Final distribution
    print("\nFinal distribution:")
    print(balanced['emotion'].value_counts())
    
    # Split and save
    emotions = split_and_save(balanced, output_dir='data_combined')
    
    print("\n" + "=" * 60)
    print("Data integration complete!")
    print(f"Output directory: data_combined/")
    print(f"Emotions: {emotions}")
    print("=" * 60)


if __name__ == "__main__":
    main()
