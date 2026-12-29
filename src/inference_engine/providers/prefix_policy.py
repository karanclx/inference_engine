"""Bounded longest-prefix-match selection at paged admission boundaries."""

from itertools import islice


LOOKAHEAD = 16
MAX_BYPASSES = 4


def prioritize(pending, slots, available, cost, prefix):
    """Move selected jobs to the front, preserving the order of all other jobs.

    Never replace a FIFO row with a more expensive reservation. Once a job has
    been skipped four times, no younger job may cross it until it is admitted.
    """
    if slots < 1 or len(pending) < 2:
        return 0
    if not prefix.edges and not (prefix.secondary and prefix.secondary.edges):
        return 0
    window = list(islice(pending, LOOKAHEAD))
    costs = {job: cost(job.row) for job in window}
    if len(window) <= slots and sum(costs.values()) <= available:
        return 0

    scores = {}
    selected = []
    promotions = 0
    while window and len(selected) < slots:
        head = window[0]
        best = best_score = 0
        for index, job in enumerate(window):
            if costs[job] <= min(available, costs[head]):
                if job not in scores:
                    scores[job] = prefix.match_tokens(job.row.ids, getattr(job.row, "adapter", None))
                if scores[job] > best_score:
                    best, best_score = index, scores[job]
            if job.bypasses >= MAX_BYPASSES:
                break
        if costs[window[best]] > available:
            break
        if best:
            promotions += 1
            for skipped in window[:best]:
                skipped.bypasses += 1
        chosen = window.pop(best)
        selected.append(chosen)
        available -= costs[chosen]

    if promotions:
        for _ in range(len(selected) + len(window)):
            pending.popleft()
        pending.extendleft(reversed(selected + window))
    return promotions
