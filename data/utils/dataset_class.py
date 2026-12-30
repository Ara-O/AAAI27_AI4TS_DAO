from torch.utils.data import Dataset
import torch

from data.utils.collate_fns import collate_by_num_beats

class ECGDataset(Dataset):
    collate = staticmethod(collate_by_num_beats)

    def __init__(self, data_list):
        self.data = data_list
        
        self.num_beats = [len(x[0]) for x in data_list]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        beats_list, rr, label = self.data[idx]
        beats_tensor = [torch.tensor(b) for b in beats_list]
        rr_tensor = torch.tensor(rr, dtype=torch.float32)
        return {"beats": beats_tensor, "rr": rr_tensor, "label": int(label),
                "num_beats": int(len(beats_tensor))}