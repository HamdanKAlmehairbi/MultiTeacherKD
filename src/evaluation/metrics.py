from torchmetrics.functional.classification import multiclass_accuracy


def topk_accuracy(logits, labels, num_classes, k=1):
    return multiclass_accuracy(logits, labels, num_classes=num_classes, top_k=k, average="micro").item()
