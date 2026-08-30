import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset

def process_data(file_path, mode, max_len, PAD_TOKEN=0):
    """
    Process parquet data based on mode ('train' or 'evaluation').

    Args:
        file_path (str): Path to the parquet file.
        mode (str): Mode of operation ('train' or 'evaluation').
        max_len (int): Maximum length for padding or truncation.

    Returns:
        list: Processed data.
    """
    # Load parquet data
    data = pd.read_parquet(file_path)

    # Combine "history" and "target" columns into a single sequence
    # Important: Ensure 'history' is a list and 'target' is appended correctly
    data['sequence'] = data['history'].apply(lambda x: list(x)) + data['target'].apply(lambda x: [x])

    if mode == 'train':
        # Sliding window processing
        processed_data = []
        for row in data.itertuples(index=False):
            sequence = row.sequence
            for i in range(1, len(sequence)):
                processed_data.append({
                    'history': sequence[:i],
                    'target': sequence[i]
                })
    elif mode == 'evaluation':
        # Use the last item as target and the rest as history
        processed_data = []
        for row in data.itertuples(index=False):
            sequence = row.sequence
            processed_data.append({
                'history': sequence[:-1],
                'target': sequence[-1]
            })
    else:
        raise ValueError("Mode must be 'train' or 'evaluation'.")

    # Apply padding or truncation
    for item in processed_data:
        item['history'] = pad_or_truncate(item['history'], max_len)

    return processed_data

def pad_or_truncate(sequence, max_len, PAD_TOKEN=0):
    """
    Pad or truncate a sequence to a specified maximum length.

    Args:
        sequence (list): Input sequence.
        max_len (int): Maximum length for the sequence.

    Returns:
        list: Padded or truncated sequence.
    """
    if len(sequence) > max_len:
        # Truncate sequence
        return sequence[-max_len:]
    else:
        # Left pad sequence with PAD_TOKEN
        return [PAD_TOKEN] * (max_len - len(sequence)) + sequence
    
def _validate_sid_depth(data, sid_depth):
    if data.ndim != 2:
        raise ValueError(
            f"Expected a 2-D SID array, but got shape {data.shape}."
        )
    full_depth = data.shape[1]
    if sid_depth is None:
        return full_depth
    if sid_depth <= 0 or sid_depth > full_depth:
        raise ValueError(
            f"sid_depth must be in [1, {full_depth}], got {sid_depth}."
        )
    return sid_depth


def item2code(code_path, codebook_size=256, sid_depth=None):
    """
    Convert itemID to code
    :param code_path: npy file path to store rqvae codes
    :return: dict item_to_code, code_to_item
    """
    data = np.load(code_path, allow_pickle=True)
    sid_depth = _validate_sid_depth(data, sid_depth)
    data = data[:, :sid_depth]

    if not np.issubdtype(data.dtype, np.integer):
        if not np.all(np.equal(data, np.floor(data))):
            raise ValueError("SID values must be integers.")
        data = data.astype(np.int64)
    if np.any(data < 0) or np.any(data >= codebook_size):
        raise ValueError(
            "Every SID value must be in [0, codebook_size). "
            f"Observed min={data.min()}, max={data.max()}, "
            f"codebook_size={codebook_size}."
        )

    item_to_code = {}
    code_to_items = {}
    
    # for index, code in enumerate(data):
    #     item_to_code[index + 1] = code
    #     code_to_item[tuple(code)] = index + 1
    for index, code in enumerate(data):
        offsets = [int(c) + i * codebook_size + 1 for i, c in enumerate(code)]
        item_to_code[index + 1] = offsets
        code_to_items.setdefault(tuple(offsets), []).append(index + 1)

    return item_to_code, code_to_items

class GenRecDataset(Dataset):
    def __init__(
        self,
        dataset_path,
        code_path,
        mode,
        max_len,
        PAD_TOKEN=0,
        codebook_size=256,
        history_sid_depth=None,
        target_sid_depth=None,
    ):
        """
        Initialize the GenRecDataset.
        Args:
            dataset_path (str): Path to the dataset file.
            code_path (str): Path to the item-to-code mapping file.
            mode (str): Mode of operation ('train' or 'evaluation').
            max_len (int): Maximum length for padding or truncation.
            PAD_TOKEN (int, optional): Token used for padding. Defaults to 0.
        """
        self.dataset_path = dataset_path
        self.code_path = code_path
        self.mode = mode
        self.max_len = max_len
        self.PAD_TOKEN = PAD_TOKEN
        self.codebook_size = codebook_size

        raw_codes = np.load(code_path, allow_pickle=True)
        full_depth = _validate_sid_depth(raw_codes, None)
        self.history_sid_depth = (
            full_depth if history_sid_depth is None else history_sid_depth
        )
        self.target_sid_depth = (
            full_depth if target_sid_depth is None else target_sid_depth
        )

        # Keep history and target depths independent. This supports the
        # privileged-history zero-shot diagnostic (full history -> SID prefix).
        self.history_item_to_code, _ = item2code(
            code_path,
            codebook_size=codebook_size,
            sid_depth=self.history_sid_depth,
        )
        self.item_to_code, self.code_to_items = item2code(
            code_path,
            codebook_size=codebook_size,
            sid_depth=self.target_sid_depth,
        )
        # Backward-compatible name. Basket SIDs are one-to-many, so values are
        # lists rather than individual item IDs.
        self.code_to_item = self.code_to_items
        # Process the dataset
        self.data = self._prepare_data()

    def _encode_item(self, item_id, mapping, sid_depth):
        item_id = int(item_id)
        if item_id == self.PAD_TOKEN:
            return [self.PAD_TOKEN] * sid_depth
        if item_id not in mapping:
            raise KeyError(
                f"Item ID {item_id} has no SID in {self.code_path}. "
                "Check ItemID ordering and code-file alignment."
            )
        return mapping[item_id]
        
    def _prepare_data(self):
        """
        Process the dataset and convert items to codes.
        Returns:
            list: Processed data with items converted to codes.
        """
        # Process the data using the process_data function
        processed_data = process_data(
            self.dataset_path, self.mode, self.max_len, self.PAD_TOKEN
        )
        # Convert items to codes
        for item in processed_data:
            target_item_id = int(item['target'])
            item['history'] = [
                self._encode_item(
                    x,
                    self.history_item_to_code,
                    self.history_sid_depth,
                )
                for x in item['history']
            ]
            item['target'] = self._encode_item(
                target_item_id,
                self.item_to_code,
                self.target_sid_depth,
            )
            item['target_item_id'] = target_item_id
        return processed_data
    
    def __getitem__(self, index):
        """
        Get a single data item by index.
        Args:
            index (int): Index of the data item.
        Returns:
            dict: A dictionary containing 'history' and 'target'.
        """
        return self.data[index]
    
    def __len__(self):
        """
        Get the total number of data.
        Returns:
            int: Total number of data.
        """
        return len(self.data)
    
if __name__ == "__main__":
    # Example usage
    dataset_path = '../data/Beauty/train.parquet'
    code_path = '../data/Beauty/Beauty_t5_rqvae.npy'
    mode = 'train'  # or 'train'
    max_len = 20

    dataset = GenRecDataset(dataset_path, code_path, mode, max_len)
    print("Number of items in dataset:", len(dataset))

    print("First five items in dataset:", [dataset[i] for i in range(5)])
    
