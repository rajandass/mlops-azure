import hashlib
import numpy as np

def get_dataset_hash(X, y):
    """Generate a hash for the dataset."""
    data_bytes = np.concatenate([X.flatten(), y.flatten()]).tobytes()
    return hashlib.md5(data_bytes).hexdigest()