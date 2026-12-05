class SimilarityDiagnostics:
    def __init__(self, contamination_threshold=.90):
        self.thresholds = {"contamination": contamination_threshold}
        self.samples = {kind: {"at_or_below": [], "above": []} for kind in self.thresholds}

    def observe(self, kind, scores, left_ids, right_ids, valid=None):
        import numpy as np
        threshold = self.thresholds[kind]
        for side, mask in (("at_or_below", scores <= threshold), ("above", scores > threshold)):
            if valid is not None:
                mask = mask & valid
            positions = np.flatnonzero(mask)
            if not len(positions):
                continue
            distances = np.abs(scores.flat[positions] - threshold)
            nearest = positions[np.argsort(distances, kind="stable")[:10]]
            entries = self.samples[kind][side]
            for position in nearest:
                row, column = np.unravel_index(int(position), scores.shape)
                entries.append({"left_id": left_ids[row], "right_id": right_ids[column],
                                "cosine": float(scores[row, column])})
            unique = {(item["left_id"], item["right_id"]): item for item in entries}
            self.samples[kind][side] = sorted(unique.values(), key=lambda item: (
                abs(item["cosine"] - threshold), item["left_id"], item["right_id"]))[:10]

    def report(self):
        return {kind: {"threshold": threshold, "samples": self.samples[kind]}
                for kind, threshold in self.thresholds.items()}
