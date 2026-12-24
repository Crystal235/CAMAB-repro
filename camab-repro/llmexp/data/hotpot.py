from llmexp.utils.hotpot_helper import HotpotSample
from typing import Dict
from datasets import load_dataset, Dataset

class HotpotDataset(Dataset):
    def __init__(self, split='validation'):
        """
        Initialize Dataset.
        
        Args:
            dataset (str): Name of the dataset to load
        """
        self.dataset = load_dataset('hotpotqa/hotpot_qa', "fullwiki", split=split)
        
    def __len__(self) -> int:
        """Return the number of items in the dataset."""
        return len(self.dataset)
    
    def __getitem__(self, idx) -> Dict:
        item = self.dataset[idx]
        hotpot_sample = HotpotSample(item)

        sentences = hotpot_sample.flattened_contexts
        question = hotpot_sample.question
        supporting_facts_indices = hotpot_sample.flattened_supporting_facts_indices

        return {
            "sentences": sentences,
            "question": question,
            "supporting_facts_indices": supporting_facts_indices,
        }


