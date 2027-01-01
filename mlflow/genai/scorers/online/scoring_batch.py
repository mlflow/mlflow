"""Splits a scoring job between judges and tracks how far each judge got."""

from dataclasses import dataclass, field

from mlflow.genai.scorers.base import Scorer

# (timestamp in milliseconds, trace or session ID). Items are scored in this order. An empty ID
# comes before every item with the same timestamp.
Position = tuple[int, str]


@dataclass
class ScoringBatch:
    """What one job scores with the scorers that share a filter and a start position."""

    start: Position
    scorers: list[Scorer]
    # Last fetched item, if the fetch hit the limit and the filter may match later items
    capped_at: Position | None = None
    # Scorers selected for each sampled item, in scoring order
    sampled: dict[Position, list[Scorer]] = field(default_factory=dict)
    # The sampled items this job scores: always the first ones
    kept: list[Position] = field(default_factory=list)

    @property
    def is_behind(self) -> bool:
        return self.capped_at is not None or len(self.kept) < len(self.sampled)

    def add_sampled(self, position: Position, selected: list[Scorer]) -> None:
        """Add an item with those of the `selected` scorers that belong to this batch."""
        names = {scorer.name for scorer in self.scorers}
        if own := [scorer for scorer in selected if scorer.name in names]:
            self.sampled[position] = own


def split_by_start(
    scorers: list[Scorer], scorer_positions: dict[str, Position], default_start: Position
) -> list[ScoringBatch]:
    batches: dict[Position, ScoringBatch] = {}
    for scorer in scorers:
        start = scorer_positions.get(scorer.name, default_start)
        batches.setdefault(start, ScoringBatch(start=start, scorers=[])).scorers.append(scorer)
    return list(batches.values())


def share_job_limit(batches: list[ScoringBatch], limit: int) -> None:
    """
    Choose the items to score, at most `limit` distinct ones in total.

    Half of the job is shared equally between batches, so that a batch with a long backlog does not
    starve the others. The rest goes to the oldest items, so that batches with overlapping filters
    converge on the same items instead of using up the job with different ones.
    """
    reserved = max(limit // (2 * max(len(batches), 1)), 1)
    candidates = sorted(
        (min(rank, reserved), position, i)
        for i, batch in enumerate(batches)
        for rank, position in enumerate(batch.sampled)
    )
    chosen: set[Position] = set()
    for _, position, i in candidates:
        if position not in chosen and len(chosen) == limit:
            break
        chosen.add(position)
        batches[i].kept.append(position)


def merge_kept_scorers(batches: list[ScoringBatch]) -> dict[Position, list[Scorer]]:
    """Return the scorers to run on each chosen item, in scoring order and without duplicates."""
    merged: dict[Position, dict[str, Scorer]] = {}
    for batch in batches:
        for position in batch.kept:
            by_name = merged.setdefault(position, {})
            for scorer in batch.sampled[position]:
                by_name.setdefault(scorer.name, scorer)
    return {position: list(merged[position].values()) for position in sorted(merged)}


def next_positions(
    batches: list[ScoringBatch],
    previous: Position | None,
    window_end_ms: int,
    scored_ids: set[str],
) -> tuple[Position, dict[str, Position]]:
    """
    Compute where the next job resumes.

    Args:
        batches: The batches of this job.
        previous: The shared position this job started from, if any.
        window_end_ms: End of this job's time window.
        scored_ids: IDs of the items that could be loaded and scored.

    Returns:
        The shared position, and the positions of the scorers that are behind it by scorer name.
    """
    reached: list[Position] = []
    behind: dict[str, Position] = {}
    for batch in batches:
        scored = [position for position in batch.kept if position[1] in scored_ids]
        if batch.capped_at is not None and len(scored) == len(batch.sampled):
            # Skip the rest of the page, which was not sampled, instead of fetching it again
            position = batch.capped_at
        elif scored:
            position = scored[-1]
        elif len(batch.kept) < len(batch.sampled):
            position = batch.kept[-1] if batch.kept else batch.start
        elif batch.capped_at is not None:
            position = batch.capped_at
        else:
            continue
        reached.append(position)
        if batch.is_behind:
            behind.update((scorer.name, position) for scorer in batch.scorers)

    if not reached:
        return (window_end_ms, ""), {}

    # Never move the shared position back: scorers that are not behind have already scored
    # everything up to it.
    shared = max(reached if previous is None else [*reached, previous])
    return shared, {name: position for name, position in behind.items() if position < shared}
