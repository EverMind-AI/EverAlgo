"""What a host does with an item's sources (``_items``) when Episodes are deleted, without calling the model.

:func:`drop_deleted_sources` takes deleted Episodes out of a stored profile: an item every source of which was deleted
is removed, an item that lost only some keeps the rest and is marked ``source_ids_lost``, and a pending entry that came
from a deleted Episode is dropped. :func:`infer_sources` fills in sources, from the dates their grounding names, for
items stored before the host passed Episode ids; such sources are marked ``source_ids_inferred`` and never let an
item be removed outright.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import UTC
from typing import TYPE_CHECKING, Any

from everalgo.user_memory.profile._items import (
    MAX_SOURCES,
    SOURCES,
    SOURCES_INCOMPLETE,
    SOURCES_INFERRED,
    SOURCES_LOST,
    _Item,
    _source_id,
)
from everalgo.user_memory.profile._merge import _profile_from_buckets
from everalgo.user_memory.profile._pending import _dates_in, _day

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Mapping, Sequence
    from datetime import tzinfo

    from everalgo.types import Episode, Profile

# The package's name rather than this module's: hosts collect the log contract under it.
logger = logging.getLogger("everalgo.user_memory.profile")

_BUCKETS = ("explicit_info", "implicit_traits")


@dataclass(frozen=True)
class SourceCleanup:
    """What :func:`drop_deleted_sources` did to a profile.

    Attributes:
        profile: The profile to store: removed items gone, kept items without the deleted ids, its ``summary`` derived
            again from its items, its ``timestamp`` and extra fields kept, the ``pending`` extra without the dropped
            entries.
        removed: The items taken out, each as stored: every Episode it came from was deleted.
        lost: The items kept that lost some sources, as now stored (marked ``source_ids_lost``). What they say may
            still come from a deleted Episode; only reading their remaining Episodes again can tell.
        unsourced: The items that record no sources, left as they are. Nothing tells whether a deleted Episode is in
            them: items stored before the host passed Episode ids, or items a host wrote itself.
        pending_dropped: The pending entries dropped.
    """

    profile: Profile
    removed: list[_Item] = field(default_factory=list)
    lost: list[_Item] = field(default_factory=list)
    unsourced: list[_Item] = field(default_factory=list)
    pending_dropped: int = 0


def drop_deleted_sources(profile: Profile, deleted: Collection[str]) -> SourceCleanup:
    """Take the deleted Episodes ``deleted`` (their ``source_id`` values) out of ``profile``.

    For each item that records sources and names a deleted id:

    - every id it names deleted, none of them inferred and none left unrecorded (``source_ids_incomplete``): the item
      is removed;
    - otherwise: the deleted ids are taken off and the item is marked ``source_ids_lost``.

    Items naming no deleted id and items recording no sources stay as they are. A pending entry naming a deleted id is
    dropped. The do-not-record list stays: deleting a conversation does not withdraw a request made in it.

    Args:
        profile: The stored profile, with the extra fields the extractor returned.
        deleted: The ids of the deleted Episodes.

    Returns:
        The new profile and what changed; ``profile`` itself is left untouched.
    """
    gone = set(deleted)
    result: dict[str, list[_Item]] = {}
    removed: list[_Item] = []
    lost: list[_Item] = []
    unsourced: list[_Item] = []
    for bucket in _BUCKETS:
        kept: list[_Item] = []
        for item in getattr(profile, bucket):
            fields = item.model_dump(exclude_unset=True)
            if SOURCES not in fields:
                unsourced.append(item)
                kept.append(item)
                continue
            ids = list(fields[SOURCES] or [])
            remaining = [sid for sid in ids if sid not in gone]
            if len(remaining) == len(ids):
                kept.append(item)
            elif not remaining and not fields.get(SOURCES_INCOMPLETE) and not fields.get(SOURCES_INFERRED):
                removed.append(item)
            else:
                marked = item.model_copy(update={SOURCES: remaining, SOURCES_LOST: True})
                lost.append(marked)
                kept.append(marked)
        result[bucket] = kept

    extra = dict(profile.model_extra or {})
    pending = extra.get("pending")
    pending_dropped = 0
    if isinstance(pending, list):
        kept_entries = [entry for entry in pending if not gone & set(_entry_sources(entry))]
        pending_dropped = len(pending) - len(kept_entries)
        extra["pending"] = kept_entries
    new = _profile_from_buckets(
        owner_id=profile.owner_id,
        timestamp=profile.timestamp,
        explicit_info=result["explicit_info"],
        implicit_traits=result["implicit_traits"],
    )
    if extra:
        new = type(new).model_validate({**new.model_dump(exclude_unset=True), **extra})
    logger.info(
        "profile sources dropped: deleted=%d removed=%d lost=%d unsourced=%d pending_dropped=%d",
        len(gone),
        len(removed),
        len(lost),
        len(unsourced),
        pending_dropped,
    )
    return SourceCleanup(profile=new, removed=removed, lost=lost, unsourced=unsourced, pending_dropped=pending_dropped)


def _entry_sources(entry: Mapping[str, Any]) -> Iterable[str]:
    value = entry.get(SOURCES) if isinstance(entry, dict) else None
    return value if isinstance(value, list) else []


def infer_sources(profile: Profile, episodes: Sequence[Episode], *, tz: tzinfo = UTC) -> Profile:
    """Fill in sources, from dates, for the items and pending entries of ``profile`` that record none.

    An item's sources become the Episodes of ``episodes`` (those carrying a ``source_id``) observed on a day its
    grounding names or on the day of its ``observed_at``, the newest :data:`MAX_SOURCES`. It is marked
    ``source_ids_inferred``, and ``source_ids_incomplete`` when the cut dropped ids. An item for which no Episode
    matches keeps recording none. Items that already record sources are left as they are.

    Args:
        profile: The stored profile.
        episodes: The owner's live Episodes the profile may have come from, each with its ``source_id``.
        tz: The zone the dates in the grounding were written in: the one the extractor was called with.

    Returns:
        The profile with the sources filled in; ``profile`` itself is left untouched.
    """
    by_day: dict[str, list[str]] = {}
    for episode in sorted(episodes, key=lambda e: e.timestamp):
        sid = _source_id(episode)
        if sid is not None:
            by_day.setdefault(_day(episode.timestamp, tz=tz), []).append(sid)

    def _inferred(fields: Mapping[str, Any]) -> dict[str, Any]:
        grounding = fields.get("evidence") or fields.get("basis") or ""
        days = _dates_in(grounding if isinstance(grounding, str) else "")
        observed_at = fields.get("observed_at")
        if isinstance(observed_at, int):
            days.add(_day(observed_at, tz=tz))
        ids = list(dict.fromkeys(sid for day in sorted(days) for sid in by_day.get(day, [])))
        if not ids:
            return {}
        out: dict[str, Any] = {SOURCES: ids[-MAX_SOURCES:], SOURCES_INFERRED: True}
        if len(ids) > MAX_SOURCES:
            out[SOURCES_INCOMPLETE] = True
        return out

    buckets: dict[str, list[_Item]] = {}
    filled = 0
    for bucket in _BUCKETS:
        items: list[_Item] = []
        for item in getattr(profile, bucket):
            fields = item.model_dump(exclude_unset=True)
            added = {} if SOURCES in fields else _inferred(fields)
            filled += bool(added)
            items.append(item.model_copy(update=added) if added else item)
        buckets[bucket] = items
    extra = dict(profile.model_extra or {})
    pending = extra.get("pending")
    if isinstance(pending, list):
        extra["pending"] = [
            {**entry, **_inferred(entry)} if isinstance(entry, dict) and SOURCES not in entry else entry
            for entry in pending
        ]
    logger.info("profile sources inferred: items=%d episodes=%d", filled, len(episodes))
    return type(profile).model_validate({**profile.model_dump(exclude_unset=True), **_buckets_dump(buckets), **extra})


def _buckets_dump(buckets: Mapping[str, Sequence[_Item]]) -> dict[str, Any]:
    """The buckets as the dicts a profile is validated from."""
    return {name: [item.model_dump(exclude_unset=True) for item in items] for name, items in buckets.items()}
