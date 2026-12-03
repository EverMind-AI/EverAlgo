"""Stored-item vocabulary shared by rendering, merging and the extractor.

The item union, the label field of each bucket, the caps, label matching, dating and the item's sources.

Sources. When the host gives each Episode an id (the extra field ``source_id``), every item the Episode path writes
records the ids of the Episodes it came from in the extra field ``source_ids``, oldest first. The fields are never shown
to the model. Sources only grow while an item lives: an update, a merge or a deduplicated copy adds its sources to the
item's, since the new wording can still carry what the earlier Episodes said. At most :data:`MAX_SOURCES` are kept, the
newest. ``source_ids_incomplete`` true says the item may also come from Episodes it does not list: it lost older ids to the
cap, or an item stored without sources (written before the host passed ids) went into it. ``source_ids_inferred`` true
marks sources a host filled in from dates (:func:`everalgo.user_memory.profile.infer_sources`) rather than from found
quotes. ``source_ids_lost`` true says some of the item's Episodes were deleted while it was kept
(:func:`everalgo.user_memory.profile.drop_deleted_sources`): it may still say what they said.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from everalgo.types import ExplicitInfoItem, ImplicitTraitItem, Profile

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from everalgo.types import Episode

_Item = ExplicitInfoItem | ImplicitTraitItem

# The field naming each bucket's group: a key many atomic items share, never a unique key.
_LABEL_FIELDS = {"explicit_info": "category", "implicit_traits": "trait"}
_PROFILE_MAX_ITEMS = 60
_PROFILE_MAX_PER_CATEGORY = 8
# In ascii_width units (East Asian wide characters count 2): a guard against runaway concatenation, not a style rule.
_ITEM_WIDTH_BACKSTOP = 250
_OBSERVED_AT = "observed_at"

# The Episode extra field holding the host's id for it, and the item fields recording where an item came from.
SOURCE_ID = "source_id"
SOURCES = "source_ids"
SOURCES_INCOMPLETE = "source_ids_incomplete"
SOURCES_INFERRED = "source_ids_inferred"
SOURCES_LOST = "source_ids_lost"
#: The most source ids an item keeps, the newest; past it the item carries ``source_ids_incomplete``.
MAX_SOURCES = 32
_SOURCE_KEYS = (SOURCES, SOURCES_INCOMPLETE, SOURCES_INFERRED, SOURCES_LOST)


def _source_id(episode: Episode) -> str | None:
    """The host's id for ``episode`` (its extra field ``source_id``), or None when it carries none."""
    value = (episode.model_extra or {}).get(SOURCE_ID)
    return value if isinstance(value, str) and value else None


def _source_ids(episodes: Iterable[Episode]) -> list[str]:
    """The ids of ``episodes`` that carry one, in order, each once."""
    return list(dict.fromkeys(sid for episode in episodes if (sid := _source_id(episode)) is not None))


def _source_fields(item: _Item | Mapping[str, Any]) -> dict[str, Any]:
    """The item's source fields, those it holds."""
    fields = item if not isinstance(item, ExplicitInfoItem | ImplicitTraitItem) else item.model_dump(exclude_unset=True)
    return {key: fields[key] for key in _SOURCE_KEYS if key in fields}


def _join_sources(*holders: _Item | Mapping[str, Any]) -> dict[str, Any]:
    """The source fields of one item standing for all of ``holders``, oldest first; {} when none records sources.

    A holder is a stored item or the fields an operation writes. The ids are joined in order, each once, and cut to the
    newest :data:`MAX_SOURCES`. The result is incomplete when a holder was, when the cut dropped ids, or when a stored
    item without sources joins one with them: what that item says came from Episodes nobody recorded. Fields without
    sources add nothing (the operation names no Episode). The result is inferred when a holder was.
    """
    fields = [_source_fields(holder) for holder in holders]
    if not any(SOURCES in f for f in fields):
        return {}
    joined = list(dict.fromkeys(sid for f in fields for sid in f.get(SOURCES) or []))
    unrecorded = any(
        isinstance(holder, ExplicitInfoItem | ImplicitTraitItem) and SOURCES not in f
        for holder, f in zip(holders, fields, strict=True)
    )
    out: dict[str, Any] = {SOURCES: joined[-MAX_SOURCES:]}
    if unrecorded or len(joined) > MAX_SOURCES or any(f.get(SOURCES_INCOMPLETE) for f in fields):
        out[SOURCES_INCOMPLETE] = True
    for flag in (SOURCES_INFERRED, SOURCES_LOST):
        if any(f.get(flag) for f in fields):
            out[flag] = True
    return out


def _with_sources(item: _Item, *others: _Item | Mapping[str, Any]) -> _Item:
    """``item`` with the sources of ``others`` joined to its own; ``item`` itself when nothing is added."""
    joined = _join_sources(item, *others)
    if not joined or joined == _source_fields(item):
        return item
    return item.model_copy(update=joined)


def _dated_buckets(profile: Profile) -> tuple[list[_Item], list[_Item]]:
    """The profile's two buckets with every item dated, exactly as both the renderers and ``_apply_ops`` see them."""
    return (
        _fill_observed_at(profile.explicit_info, profile.timestamp),
        _fill_observed_at(profile.implicit_traits, profile.timestamp),
    )


def _fill_observed_at(items: Sequence[_Item], observed_at: int) -> list[_Item]:
    """The items, each one without a date given ``observed_at`` — a profile's own date for items stored undated."""
    return [
        item if item.observed_at is not None else item.model_copy(update={_OBSERVED_AT: observed_at}) for item in items
    ]


def _label(item: _Item) -> str | None:
    """The item's group label as stored: ``category`` for explicit_info, ``trait`` for implicit_traits."""
    return item.category if isinstance(item, ExplicitInfoItem) else item.trait


def _item_label(item: _Item) -> str | None:
    """The item's stripped label, or None when it carries no usable one."""
    label = _label(item)
    return label.strip() if label is not None and label.strip() else None


def _in_group(item: _Item, wanted: str) -> bool:
    """True when the item's label matches the already-normalised ``wanted``."""
    label = _item_label(item)
    return label is not None and _normalize(label) == wanted


def _normalize(text: str) -> str:
    """Fold whitespace runs and case, so a restated item still matches the copy already stored."""
    return " ".join(text.split()).casefold()
