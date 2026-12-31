"""Shared prompt packing for real and simulated prefill."""


def group_size(waiting, budget):
    """Charge left padding too. A zero result requests one partial row."""
    width = count = 0
    for job in waiting:
        width = max(width, len(job.row.ids))
        if width * (count + 1) > budget:
            break
        count += 1
    return count
