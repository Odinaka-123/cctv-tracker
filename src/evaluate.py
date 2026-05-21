import numpy as np
from collections import defaultdict


def compute_iou(boxA: list, boxB: list) -> float:
    """Compute IoU between two boxes [x1,y1,x2,y2]."""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    inter = max(0, xB - xA) * max(0, yB - yA)
    if inter == 0:
        return 0.0

    areaA = (boxA[2]-boxA[0]) * (boxA[3]-boxA[1])
    areaB = (boxB[2]-boxB[0]) * (boxB[3]-boxB[1])
    return inter / float(areaA + areaB - inter)


class MOTEvaluator:
    """
    Accumulates per-frame tracking results and computes
    MOTA, MOTP, ID switches, precision, recall.
    """

    def __init__(self, iou_threshold: float = 0.5):
        self.iou_threshold  = iou_threshold
        self.total_gt       = 0
        self.total_fp       = 0
        self.total_fn       = 0
        self.total_id_sw    = 0
        self.total_matched  = 0
        self.total_iou      = 0.0
        self._prev_matches  = {}   # gt_id -> track_id

    def update(self, gt_boxes: list, gt_ids: list,
               pred_boxes: list, pred_ids: list):
        """
        gt_boxes  : list of [x1,y1,x2,y2] ground-truth boxes
        gt_ids    : list of int ground-truth object IDs
        pred_boxes: list of [x1,y1,x2,y2] predicted boxes
        pred_ids  : list of int predicted track IDs
        """
        n_gt   = len(gt_boxes)
        n_pred = len(pred_boxes)
        self.total_gt += n_gt

        if n_gt == 0 and n_pred == 0:
            return

        # Build IoU matrix
        iou_matrix = np.zeros((n_gt, n_pred))
        for i, gb in enumerate(gt_boxes):
            for j, pb in enumerate(pred_boxes):
                iou_matrix[i, j] = compute_iou(gb, pb)

        # Greedy matching
        matched_gt   = set()
        matched_pred = set()
        matches      = {}   # gt_idx -> pred_idx

        iou_flat = np.argsort(-iou_matrix.flatten())
        for idx in iou_flat:
            i, j = divmod(idx, max(n_pred, 1))
            if i >= n_gt or j >= n_pred:
                continue
            if iou_matrix[i, j] < self.iou_threshold:
                break
            if i in matched_gt or j in matched_pred:
                continue
            matches[i] = j
            matched_gt.add(i)
            matched_pred.add(j)

        # FP / FN
        self.total_fn += n_gt   - len(matches)
        self.total_fp += n_pred - len(matches)

        # ID switches + MOTP accumulation
        new_prev = {}
        for gi, pi in matches.items():
            gt_id   = gt_ids[gi]
            pred_id = pred_ids[pi]
            self.total_matched += 1
            self.total_iou     += iou_matrix[gi, pi]

            if gt_id in self._prev_matches and \
               self._prev_matches[gt_id] != pred_id:
                self.total_id_sw += 1

            new_prev[gt_id] = pred_id

        self._prev_matches = new_prev

    def summary(self) -> dict:
        denom_mota = self.total_gt if self.total_gt > 0 else 1
        mota = 1 - (self.total_fp + self.total_fn + self.total_id_sw) / denom_mota

        motp = self.total_iou / self.total_matched \
               if self.total_matched > 0 else 0.0

        precision = self.total_matched / (self.total_matched + self.total_fp) \
                    if (self.total_matched + self.total_fp) > 0 else 0.0

        recall = self.total_matched / (self.total_matched + self.total_fn) \
                 if (self.total_matched + self.total_fn) > 0 else 0.0

        return {
            "MOTA":       round(mota  * 100, 2),
            "MOTP":       round(motp  * 100, 2),
            "Precision":  round(precision * 100, 2),
            "Recall":     round(recall    * 100, 2),
            "ID_Switches": self.total_id_sw,
            "FP":          self.total_fp,
            "FN":          self.total_fn,
            "Matched":     self.total_matched,
            "Total_GT":    self.total_gt,
        }

    def print_summary(self):
        s = self.summary()
        print("\n===== MOT Evaluation =====")
        for k, v in s.items():
            print(f"  {k:<15}: {v}")
        print("==========================\n")


if __name__ == "__main__":
    # Quick sanity check with dummy data
    ev = MOTEvaluator(iou_threshold=0.5)

    gt_boxes  = [[10,10,50,50], [100,100,200,200]]
    gt_ids    = [1, 2]
    pred_boxes = [[12,12,52,52], [102,102,202,202]]
    pred_ids   = [1, 2]

    for _ in range(10):
        ev.update(gt_boxes, gt_ids, pred_boxes, pred_ids)

    ev.print_summary()