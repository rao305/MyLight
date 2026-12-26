"""Training pack provenance and location-disjoint fold checks."""

from collections import Counter, defaultdict

from mylight.association.ego_lane_model import CNN_CLASSES


def audit_rows(rows: list[dict]) -> dict:
    """Check training identities and count independent locations, not just frames."""
    if not rows:
        raise ValueError("empty training pack")
    seen = set()
    files = set()
    segment_cluster = {}
    class_clusters = defaultdict(set)
    class_segments = defaultdict(set)
    frames = Counter()
    for r in rows:
        y, segment, cluster = r["movement"], str(r["segment_id"]), str(r["cluster"])
        if y not in CNN_CLASSES:
            raise ValueError(f"unsupported movement: {y}")
        key = (segment, str(r["timestamp"]))
        if key in seen or r["file"] in files:
            raise ValueError(f"duplicate training frame: {key}")
        seen.add(key)
        files.add(r["file"])
        if segment_cluster.setdefault(segment, cluster) != cluster:
            raise ValueError(f"segment {segment} spans multiple location clusters")
        frames[y] += 1
        class_clusters[y].add(cluster)
        class_segments[y].add(segment)
    return {
        y: {
            "frames": frames[y],
            "segments": len(class_segments[y]),
            "location_clusters": len(class_clusters[y]),
        }
        for y in CNN_CLASSES
    }


def validate_folds(rows, folds, k: int) -> None:
    clusters = [str(r["cluster"]) for r in rows]
    for f in range(k):
        train = {c for c, split in zip(clusters, folds, strict=True) if split != f}
        valid = {c for c, split in zip(clusters, folds, strict=True) if split == f}
        if not train or not valid or train & valid:
            raise ValueError(f"invalid location split for fold {f}")
        labels = {r["movement"] for r, split in zip(rows, folds, strict=True) if split != f}
        if labels != set(CNN_CLASSES):
            raise ValueError(f"fold {f} training missing classes: {set(CNN_CLASSES) - labels}")
