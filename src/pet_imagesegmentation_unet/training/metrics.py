import torch


class SegmentationMetrics:

    def __init__(self, threshold=0.5, smooth=1e-6):

        self.threshold = threshold
        self.smooth = smooth

    @torch.no_grad()
    def confusion_matrix(self, logits, targets):

        predictions = torch.sigmoid(logits)

        predictions = (
            predictions >= self.threshold
        ).float()

        predictions = predictions.flatten(start_dim=1)
        targets = targets.flatten(start_dim=1)

        tp = (predictions * targets).sum(dim=1)

        tn = (
            (1 - predictions) * (1 - targets)
        ).sum(dim=1)

        fp = (
            predictions * (1 - targets)
        ).sum(dim=1)

        fn = (
            (1 - predictions) * targets
        ).sum(dim=1)

        return tp, tn, fp, fn

    def dice_score(self, tp, fp, fn):

        # Implement Dice Score
        dice_score=(2*tp+ self.smooth)/(2*tp+fp+fn+self.smooth)
        return dice_score

    def iou_score(self, tp, fp, fn):
        return (tp+ self.smooth)    /(tp+fp+fn+self.smooth)

    def accuracy(self, tp, tn, fp, fn):
        return (tp + tn + self.smooth) / (tp + tn + fp + fn + self.smooth)

    def precision(self, tp, fp):
        return (tp+ self.smooth) / (tp + fp + self.smooth)

    def recall(self, tp, fn):
        return (tp+ self.smooth) / (tp + fn + self.smooth)

    def calculate_metrics(self, logits, targets):
        tp, tn, fp, fn = self.confusion_matrix(
            logits, targets
        )

        return {
            "dice": self.dice_score(tp, fp, fn),
            "iou": self.iou_score(tp, fp, fn),
            "accuracy": self.accuracy(tp, tn, fp, fn),
            "precision": self.precision(tp, fp),
            "recall": self.recall(tp, fn)
        }

if __name__ == "__main__":
    logits = torch.randn(
        16, 1, 128, 128,
        requires_grad=True
    )

    targets = torch.randint(
        0, 2, (16, 1, 128, 128)
    ).float()

    metrics = SegmentationMetrics()

    results = metrics.calculate_metrics(logits, targets)

    for metric_name, metric_value in results.items():
        print(f"{metric_name}: {metric_value.mean().item():.4f}")