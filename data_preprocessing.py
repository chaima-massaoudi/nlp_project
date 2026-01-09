"""
Comprehensive Data Preprocessing for Emotion Detection
Includes: text cleaning, normalization, lemmatization, and data combination
"""

import os
import re
import string
import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional
from collections import Counter
import nltk
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords, wordnet
from nltk import pos_tag
import contractions

# Download required NLTK data
def download_nltk_data():
    """Download required NLTK resources."""
    resources = ['punkt', 'punkt_tab', 'wordnet', 'stopwords', 'averaged_perceptron_tagger', 
                 'averaged_perceptron_tagger_eng', 'omw-1.4']
    for resource in resources:
        try:
            nltk.download(resource, quiet=True)
        except:
            pass

download_nltk_data()


class TextPreprocessor:
    """Advanced text preprocessing for emotion detection."""
    
    def __init__(self, 
                 remove_stopwords: bool = False,  # Keep stopwords for emotion context
                 lemmatize: bool = True,
                 expand_contractions: bool = True,
                 remove_special_chars: bool = True,
                 lowercase: bool = True):
        self.remove_stopwords = remove_stopwords
        self.lemmatize = lemmatize
        self.expand_contractions = expand_contractions
        self.remove_special_chars = remove_special_chars
        self.lowercase = lowercase
        
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        
        # Keep emotion-relevant stopwords
        self.emotion_words_to_keep = {
            'not', 'no', 'never', 'nothing', 'nobody', 'none', 'neither',
            'very', 'really', 'so', 'too', 'extremely', 'absolutely',
            'but', 'however', 'although', 'though',
            'i', 'me', 'my', 'myself', 'we', 'us', 'our',
            'you', 'your', 'yourself',
            'just', 'only', 'still', 'already', 'always', 'sometimes'
        }
        
        # Emotion intensifiers
        self.intensifiers = {
            'very': 1.5, 'really': 1.4, 'so': 1.3, 'extremely': 1.8,
            'absolutely': 1.7, 'totally': 1.5, 'completely': 1.6,
            'incredibly': 1.7, 'truly': 1.4, 'deeply': 1.5
        }
    
    def get_wordnet_pos(self, tag: str) -> str:
        """Map POS tag to WordNet POS."""
        tag_dict = {
            'J': wordnet.ADJ,
            'N': wordnet.NOUN,
            'V': wordnet.VERB,
            'R': wordnet.ADV
        }
        return tag_dict.get(tag[0], wordnet.NOUN)
    
    def expand_contractions_text(self, text: str) -> str:
        """Expand contractions like don't -> do not."""
        try:
            return contractions.fix(text)
        except:
            # Manual expansion for common contractions
            contraction_map = {
                "don't": "do not", "doesn't": "does not", "didn't": "did not",
                "won't": "will not", "wouldn't": "would not", "couldn't": "could not",
                "can't": "cannot", "shouldn't": "should not", "isn't": "is not",
                "aren't": "are not", "wasn't": "was not", "weren't": "were not",
                "haven't": "have not", "hasn't": "has not", "hadn't": "had not",
                "i'm": "i am", "i've": "i have", "i'll": "i will", "i'd": "i would",
                "you're": "you are", "you've": "you have", "you'll": "you will",
                "he's": "he is", "she's": "she is", "it's": "it is",
                "we're": "we are", "we've": "we have", "we'll": "we will",
                "they're": "they are", "they've": "they have", "they'll": "they will",
                "that's": "that is", "there's": "there is", "here's": "here is",
                "what's": "what is", "who's": "who is", "let's": "let us"
            }
            text_lower = text.lower()
            for contraction, expansion in contraction_map.items():
                text_lower = text_lower.replace(contraction, expansion)
            return text_lower
    
    def clean_text(self, text: str) -> str:
        """Clean and normalize text."""
        if not isinstance(text, str):
            return ""
        
        # Expand contractions first (before lowercasing)
        if self.expand_contractions:
            text = self.expand_contractions_text(text)
        
        # Lowercase
        if self.lowercase:
            text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove mentions and hashtags
        text = re.sub(r'@\w+|#\w+', '', text)
        
        # Remove HTML tags
        text = re.sub(r'<[^>]+>', '', text)
        
        # Keep emoticons that indicate emotion
        emoticons = {
            ':)': ' happy ', ':(': ' sad ', ':D': ' very happy ',
            ';)': ' playful ', ':P': ' playful ', ':/': ' confused ',
            ':O': ' surprised ', '<3': ' love ', ':(': ' sad '
        }
        for emoticon, replacement in emoticons.items():
            text = text.replace(emoticon, replacement)
        
        # Remove special characters but keep apostrophes and hyphens
        if self.remove_special_chars:
            text = re.sub(r"[^a-zA-Z0-9\s'\-]", ' ', text)
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        return text.strip()
    
    def lemmatize_text(self, text: str) -> str:
        """Lemmatize text with POS tagging."""
        try:
            tokens = word_tokenize(text)
            pos_tags = pos_tag(tokens)
            
            lemmatized = []
            for word, tag in pos_tags:
                if self.remove_stopwords and word in self.stop_words:
                    if word not in self.emotion_words_to_keep:
                        continue
                
                if self.lemmatize:
                    pos = self.get_wordnet_pos(tag)
                    word = self.lemmatizer.lemmatize(word, pos)
                
                lemmatized.append(word)
            
            return ' '.join(lemmatized)
        except Exception as e:
            return text
    
    def preprocess(self, text: str) -> str:
        """Full preprocessing pipeline."""
        text = self.clean_text(text)
        if self.lemmatize:
            text = self.lemmatize_text(text)
        return text


def load_main_dataset(data_dir: str) -> pd.DataFrame:
    """Load the main text;emotion format dataset."""
    texts = []
    emotions = []
    
    for split in ['train', 'val', 'test']:
        filepath = os.path.join(data_dir, f'{split}.txt')
        if os.path.exists(filepath):
            with open(filepath, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.rsplit(';', 1)
                    if len(parts) == 2:
                        text, emotion = parts
                        texts.append(text.strip())
                        emotions.append(emotion.strip())
    
    df = pd.DataFrame({'text': texts, 'emotion': emotions})
    print(f"Loaded main dataset: {len(df)} samples")
    return df


def load_isear_dataset(filepath: str) -> pd.DataFrame:
    """Load the ISEAR-style dataset with one-hot encoding."""
    # Format: [ 1.  0.  0.  0.  0.  0.  0.] Text
    # Emotions: joy, fear, anger, sadness, disgust, shame, guilt
    
    emotion_map = {
        0: 'joy',
        1: 'fear',
        2: 'anger',
        3: 'sadness',
        4: 'disgust',  # Map to fear or anger
        5: 'shame',    # Map to sadness
        6: 'guilt'     # Map to sadness
    }
    
    # Simplified mapping to our 6 emotions
    simplified_map = {
        'joy': 'joy',
        'fear': 'fear',
        'anger': 'anger',
        'sadness': 'sadness',
        'disgust': 'anger',  # Disgust often correlates with anger
        'shame': 'sadness',
        'guilt': 'sadness'
    }
    
    texts = []
    emotions = []
    
    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            # Parse one-hot encoding
            match = re.match(r'\[\s*([\d\.\s]+)\s*\]\s*(.+)', line)
            if match:
                encoding_str = match.group(1)
                text = match.group(2).strip()
                
                # Parse the encoding
                try:
                    encoding = [float(x) for x in encoding_str.split()]
                    if len(encoding) >= 7:
                        emotion_idx = encoding.index(1.0) if 1.0 in encoding else -1
                        if emotion_idx >= 0 and emotion_idx < 7:
                            emotion = emotion_map[emotion_idx]
                            emotion = simplified_map.get(emotion, emotion)
                            texts.append(text)
                            emotions.append(emotion)
                except:
                    continue
    
    df = pd.DataFrame({'text': texts, 'emotion': emotions})
    print(f"Loaded ISEAR dataset: {len(df)} samples")
    return df


def analyze_dataset(df: pd.DataFrame) -> Dict:
    """Analyze dataset for quality and balance."""
    analysis = {
        'total_samples': len(df),
        'emotion_distribution': df['emotion'].value_counts().to_dict(),
        'avg_text_length': df['text'].str.len().mean(),
        'min_text_length': df['text'].str.len().min(),
        'max_text_length': df['text'].str.len().max(),
        'empty_texts': (df['text'].str.len() == 0).sum(),
        'duplicate_texts': df['text'].duplicated().sum()
    }
    return analysis


def clean_and_validate_dataset(df: pd.DataFrame, preprocessor: TextPreprocessor) -> pd.DataFrame:
    """Clean dataset and remove invalid entries."""
    print(f"Original dataset size: {len(df)}")
    
    # Remove empty texts
    df = df[df['text'].str.len() > 0].copy()
    
    # Remove duplicates
    df = df.drop_duplicates(subset=['text'], keep='first')
    
    # Remove very short texts (less than 3 words)
    df = df[df['text'].str.split().str.len() >= 3].copy()
    
    # Apply preprocessing
    print("Applying text preprocessing...")
    df['text_clean'] = df['text'].apply(preprocessor.preprocess)
    
    # Remove entries where cleaning resulted in empty text
    df = df[df['text_clean'].str.len() > 0].copy()
    
    # Validate emotions
    valid_emotions = {'joy', 'sadness', 'anger', 'fear', 'love', 'surprise'}
    df = df[df['emotion'].isin(valid_emotions)].copy()
    
    print(f"Cleaned dataset size: {len(df)}")
    
    return df


def balance_dataset(df: pd.DataFrame, strategy: str = 'oversample', target_ratio: float = 0.8) -> pd.DataFrame:
    """Balance dataset using oversampling or undersampling."""
    emotion_counts = df['emotion'].value_counts()
    max_count = emotion_counts.max()
    min_count = emotion_counts.min()
    
    print(f"\nEmotion distribution before balancing:")
    print(emotion_counts)
    
    if strategy == 'oversample':
        # Oversample minority classes
        target_count = int(max_count * target_ratio)
        balanced_dfs = []
        
        for emotion in emotion_counts.index:
            emotion_df = df[df['emotion'] == emotion]
            current_count = len(emotion_df)
            
            if current_count < target_count:
                # Oversample by repeating samples
                n_samples_needed = target_count - current_count
                oversampled = emotion_df.sample(n=n_samples_needed, replace=True, random_state=42)
                emotion_df = pd.concat([emotion_df, oversampled], ignore_index=True)
            
            balanced_dfs.append(emotion_df)
        
        df_balanced = pd.concat(balanced_dfs, ignore_index=True)
    
    elif strategy == 'undersample':
        # Undersample majority classes
        target_count = int(min_count / target_ratio)
        balanced_dfs = []
        
        for emotion in emotion_counts.index:
            emotion_df = df[df['emotion'] == emotion]
            if len(emotion_df) > target_count:
                emotion_df = emotion_df.sample(n=target_count, random_state=42)
            balanced_dfs.append(emotion_df)
        
        df_balanced = pd.concat(balanced_dfs, ignore_index=True)
    
    else:
        df_balanced = df
    
    # Shuffle
    df_balanced = df_balanced.sample(frac=1, random_state=42).reset_index(drop=True)
    
    print(f"\nEmotion distribution after balancing:")
    print(df_balanced['emotion'].value_counts())
    
    return df_balanced


def split_dataset(df: pd.DataFrame, train_ratio: float = 0.8, val_ratio: float = 0.1) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split dataset into train, validation, and test sets (stratified)."""
    from sklearn.model_selection import train_test_split
    
    # First split: train + val vs test
    test_ratio = 1 - train_ratio - val_ratio
    train_val_df, test_df = train_test_split(
        df, test_size=test_ratio, stratify=df['emotion'], random_state=42
    )
    
    # Second split: train vs val
    val_adjusted_ratio = val_ratio / (train_ratio + val_ratio)
    train_df, val_df = train_test_split(
        train_val_df, test_size=val_adjusted_ratio, stratify=train_val_df['emotion'], random_state=42
    )
    
    print(f"\nDataset splits:")
    print(f"  Train: {len(train_df)} samples")
    print(f"  Validation: {len(val_df)} samples")
    print(f"  Test: {len(test_df)} samples")
    
    return train_df, val_df, test_df


def save_processed_data(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, output_dir: str):
    """Save processed datasets."""
    os.makedirs(output_dir, exist_ok=True)
    
    for df, name in [(train_df, 'train'), (val_df, 'val'), (test_df, 'test')]:
        filepath = os.path.join(output_dir, f'{name}.txt')
        with open(filepath, 'w', encoding='utf-8') as f:
            for _, row in df.iterrows():
                # Use cleaned text
                text = row.get('text_clean', row['text'])
                emotion = row['emotion']
                f.write(f"{text};{emotion}\n")
        print(f"Saved {name} data to {filepath}")


def main():
    """Main preprocessing pipeline."""
    print("=" * 60)
    print("Emotion Detection Data Preprocessing")
    print("=" * 60)
    
    # Initialize preprocessor
    preprocessor = TextPreprocessor(
        remove_stopwords=False,  # Keep for emotion context
        lemmatize=True,
        expand_contractions=True,
        remove_special_chars=True,
        lowercase=True
    )
    
    # Load all datasets
    all_data = []
    
    # Main dataset
    main_data_path = "all the data/data"
    if os.path.exists(main_data_path):
        main_df = load_main_dataset(main_data_path)
        all_data.append(main_df)
    
    # ISEAR-style dataset
    isear_path = "all the data/text.txt"
    if os.path.exists(isear_path):
        isear_df = load_isear_dataset(isear_path)
        all_data.append(isear_df)
    
    # Combine all datasets
    if all_data:
        combined_df = pd.concat(all_data, ignore_index=True)
        print(f"\nCombined dataset: {len(combined_df)} samples")
    else:
        print("No data found!")
        return
    
    # Analyze before cleaning
    print("\n--- Dataset Analysis (Before Cleaning) ---")
    analysis = analyze_dataset(combined_df)
    for key, value in analysis.items():
        print(f"  {key}: {value}")
    
    # Clean and validate
    print("\n--- Cleaning Dataset ---")
    cleaned_df = clean_and_validate_dataset(combined_df, preprocessor)
    
    # Balance dataset
    print("\n--- Balancing Dataset ---")
    balanced_df = balance_dataset(cleaned_df, strategy='oversample', target_ratio=0.7)
    
    # Split dataset
    print("\n--- Splitting Dataset ---")
    train_df, val_df, test_df = split_dataset(balanced_df, train_ratio=0.8, val_ratio=0.1)
    
    # Save processed data
    print("\n--- Saving Processed Data ---")
    output_dir = "data_processed"
    save_processed_data(train_df, val_df, test_df, output_dir)
    
    # Final analysis
    print("\n--- Final Dataset Analysis ---")
    final_analysis = analyze_dataset(balanced_df)
    for key, value in final_analysis.items():
        print(f"  {key}: {value}")
    
    print("\n" + "=" * 60)
    print("Preprocessing complete!")
    print(f"Processed data saved to: {output_dir}/")
    print("=" * 60)


if __name__ == "__main__":
    main()
