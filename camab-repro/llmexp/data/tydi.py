from typing import Dict
from datasets import load_dataset, Dataset
import re
import spacy

nlp = spacy.load("en_core_web_sm")

def split_into_sentences(text: str) -> list:
    """
    Split text into sentences while preserving punctuation using Spacy (similar to ContextCite).
    
    Args:
        text (str): Input text to split
        
    Returns:
        list: List of sentences
    """
    # First normalize newlines (convert multiple newlines to single newline)
    text = re.sub(r'\n+', '\n', text)
    
    doc = nlp(text)
    
    # Extract sentences using spacy
    sentences = [sent.text.strip() for sent in doc.sents]
    
    # Filter out empty sentences
    sentences = [s for s in sentences if s]
    
    return sentences

def split_into_paragraphs(text: str) -> list:
    """
    Split text into paragraphs using double newlines as delimiters.
    
    Args:
        text (str): Input text to split
        
    Returns:
        list: List of paragraphs
    """
    # Split on double newlines (or more) to separate paragraphs
    paragraphs = re.split(r'\n\s*\n', text)
    
    # Clean up whitespace and filter out empty paragraphs
    paragraphs = [p.strip() for p in paragraphs if p.strip()]
    
    return paragraphs



class TydiDataset(Dataset):
    def __init__(self, split="train"):
        """
        Initialize Dataset.
        
        Args:
            dataset (str): Name of the dataset to load
        """
        self.dataset = load_dataset("google-research-datasets/tydiqa", "primary_task", split='train')
        self.dataset = self.dataset.filter(lambda x: x["language"] == "english")
        
    def __len__(self) -> int:
        """Return the number of items in the dataset."""
        return len(self.dataset)
    
    def __getitem__(self, idx) -> Dict:
        """
        Get a single item from the dataset.
        
        Args:
            idx (int): Index of the item
            
        Returns:
            Dict: Dictionary containing the tokenized text and label (if available)
        """
        item = self.dataset[idx]
        text = item['document_plaintext']
        # paragraphs = split_into_paragraphs(text)
        sentences = split_into_sentences(text)
        
        question = item['question_text']
            
        return {"sentences": sentences, "question": question}
