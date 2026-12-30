import torch 

def get_class_counts(loader, num_classes: int) -> torch.Tensor:
    counts = torch.zeros(num_classes, dtype=torch.long)
    for batch in loader:
        for label in batch["label"]:
            counts[label.item()] += 1
    return counts

def format_per_class_table(title, class_names, train_counts, support,
                           precision, recall, f1,
                           train_std=None, support_std=None,
                           precision_std=None, recall_std=None, f1_std=None,
                           n_col="TestN"):
    """Fixed-width per-class table. `*_std` optional; when given, cells show m±s.
    `TrainN` is the (post-resampling) training count, `n_col` the eval support."""
    def num(m, s, dec):
        return f"{m:.{dec}f}" if s is None else f"{m:.{dec}f}±{s:.{dec}f}"
    header = (f"{'Class':<18}{'TrainN':>13}{n_col:>11}"
              f"{'Precision':>16}{'Recall':>16}{'F1':>16}")
    lines = [title, header, "-" * len(header)]
    for i, name in enumerate(class_names):
        g = lambda arr: None if arr is None else arr[i]
        lines.append(
            f"{str(name)[:17]:<18}"
            f"{num(train_counts[i], g(train_std), 0):>13}"
            f"{num(support[i], g(support_std), 0):>11}"
            f"{num(precision[i], g(precision_std), 3):>16}"
            f"{num(recall[i], g(recall_std), 3):>16}"
            f"{num(f1[i], g(f1_std), 3):>16}"
        )
    return "\n".join(lines)
