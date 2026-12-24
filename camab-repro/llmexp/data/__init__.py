from typing import Dict, Any
from .hotpot import HotpotDataset
from .tydi import TydiDataset
from .cnn import CNNDataset

class EvalDataset:
    """
    Unified dataset loader that standardizes output format across different datasets.

    Supported datasets: 'hotpot', 'tydi', 'cnn'
    Output format: {"segment": list, "question": str, "system": str}

    The segment is returned as a list of strings that can be joined using the
    join_segments() helper function according to dataset-specific conventions.
    The system message is dataset-specific to guide appropriate responses.
    """

    def __init__(self, dataset_name: str, split: str = "validation"):
        """
        Initialize the evaluation dataset.

        Args:
            dataset_name (str): Name of the dataset ('hotpot', 'tydi', 'cnn')
            split (str): Dataset split to load (default: 'test')
        """
        self.dataset_name = dataset_name.lower()
        self.split = split

        if self.dataset_name == "hotpot":
            self.dataset = HotpotDataset(split=split)
        elif self.dataset_name == "tydi":
            # TydiDataset only supports 'train' split, so we use 'train' regardless
            self.dataset = TydiDataset(split="train")
        elif self.dataset_name == "cnn":
            self.dataset = CNNDataset(split=split)
        else:
            raise ValueError(f"Unsupported dataset: {dataset_name}. Supported datasets: 'hotpot', 'tydi', 'cnn'")
    
    def __len__(self) -> int:
        """Return the number of items in the dataset."""
        return len(self.dataset)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """
        Get a single item from the dataset in standardized format.
        
        Args:
            idx (int): Index of the item
            
        Returns:
            Dict: Dictionary containing {"segment": list, "question": str, "system": str}
                  where segment is a list of strings that can be joined as needed
        """
        item = self.dataset[idx]
        
        if self.dataset_name == "hotpot":
            segment = item["sentences"]
            question = item["question"]
            supporting_facts_indices = item["supporting_facts_indices"]
            system = "You are a helpful assistant that can answer questions concisely based only on the context provided."

        elif self.dataset_name == "tydi":
            # For tydi, use sentences as segment list
            segment = item["sentences"]
            question = item["question"]
            system = "You are a helpful assistant that can answer questions concisely based only on the context provided."
            
        elif self.dataset_name == "cnn":
            # For cnn, use sentences as segment list and create summarization question
            segment = item["sentences"]
            question = "Summarize the following news article in a few sentences."
            system = "You are a helpful assistant that can summarize news articles concisely based on the provided content."
            
        if self.dataset_name == "hotpot":
            return {
                "segment": segment,
                "system": system,
                "question": question,
                "supporting_facts_indices": supporting_facts_indices
            }

        return {
            "segment": segment,
            "system": system,
            "question": question
        }
    
    def join_segments(self, segments: list) -> str:
        """
        Join segments according to this dataset's specific conventions.
        This method is robust to None or empty segments, which is useful for 
        attribution tasks where segments might be masked or removed.
        
        Args:
            segments (list): List of segment strings. Can contain None or empty strings.
            
        Returns:
            str: Joined segments according to dataset conventions.
        """
        # Filter out None or empty segments to avoid reconstruction artifacts (e.g., double spaces)
        # This handles cases where a segment is set to None/"" during perturbation
        valid_segments = [s for s in segments if s]

        # if self.dataset_name == "tydi":
        #     # For TyDi, paragraphs are separated by double newlines
        #     return "\n\n".join(valid_segments)
        
        # For hotpot, cnn, tydi, and default, we join with a single space
        return " ".join(valid_segments)
