
import torch 

def collate_by_num_beats(batch):
    beats = torch.stack([torch.stack(item["beats"]) for item in batch], dim=0)
    rr = torch.stack([item["rr"] for item in batch], dim=0)          # (B, S)
    labels = torch.tensor([item["label"] for item in batch], dtype=torch.long)
    return {"beats": beats, "rr": rr, "label": labels}
