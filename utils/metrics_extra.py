"""Generic class-wise IoU meter for the extra datasets (same interface the inference script uses)."""
import torch


class GenericMeter:
    """Class-wise intersection / union accumulator with the same interface the inference script uses
    (intersection_buf, union_buf, update, compute_iou): mIoU = mean foreground IoU over the class ids."""

    def __init__(self, class_ids, device):
        self.class_ids = torch.tensor(sorted(class_ids), device=device, dtype=torch.long)
        n = int(max(class_ids)) + 1
        self.intersection_buf = torch.zeros(2, n, device=device)
        self.union_buf = torch.zeros(2, n, device=device)

    def update(self, inter_b, union_b, class_id):
        cid = class_id.view(-1).long().to(self.intersection_buf.device)
        self.intersection_buf.index_add_(1, cid, inter_b.float().view(2, -1))
        self.union_buf.index_add_(1, cid, union_b.float().view(2, -1))

    def compute_iou(self):
        iou = self.intersection_buf / torch.clamp(self.union_buf, min=1.0)
        iou = iou.index_select(1, self.class_ids)
        return iou[1].mean() * 100, iou.mean() * 100
