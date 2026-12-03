"""Item sources: each profile item records the Episodes it came from, and a host can take deleted Episodes out.

When the host gives each Episode a ``source_id``, every item the Episode path writes records in ``source_ids`` the ids
of the narratives holding its quote (``profile._pending``); updates, merges and dropped duplicates add to them
(``profile._merge``, ``profile._compact_ops``). :func:`drop_deleted_sources` and :func:`infer_sources`
(``profile._sources``) use them without calling the model. Without ids nothing changes.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import UTC, datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any

from everalgo.testing.fake_llm import FakeLLMClient
from everalgo.types import Episode, ExplicitInfoItem, ImplicitTraitItem, Profile
from everalgo.user_memory import ProfileExtractor, SourceCleanup, drop_deleted_sources, infer_sources
from everalgo.user_memory.profile import _pending
from everalgo.user_memory.profile._compact_ops import apply_compact_ops
from everalgo.user_memory.profile._items import MAX_SOURCES

if TYPE_CHECKING:
    import pytest

_TS = 1_780_000_000_000  # 2026-05-28 UTC
_DAY = 86_400_000
_LOG_PAIR = re.compile(r"(\w+)=(.*?)(?= \w+=|$)")


def _episode(text: str, timestamp: int, source_id: str | None = None) -> Episode:
    extra = {"source_id": source_id} if source_id is not None else {}
    return Episode(owner_id=None, episode=f"Mara {text}", summary="s", timestamp=timestamp, **extra)


def _item(
    description: str, quote: str | None, *, category: str = "Identity", evidence: str = "said so", **extra: Any
) -> dict[str, Any]:
    item: dict[str, Any] = {"evidence": evidence, "description": description, "category": category, **extra}
    if quote is not None:
        item["quote"] = quote
    return item


def _init(*explicit: dict[str, Any]) -> str:
    return json.dumps({"explicit_info": list(explicit), "implicit_traits": [], "do_not_record": []})


def _operations(*operations: dict[str, Any]) -> str:
    return json.dumps({"operations": list(operations)})


def _stored(*explicit: dict[str, Any], pending: list[dict[str, Any]] | None = None, **extra: Any) -> Profile:
    data: dict[str, Any] = {"owner_id": "u1", "summary": "s", "timestamp": _TS, "explicit_info": list(explicit)}
    if pending is not None:
        data["pending"] = pending
    return Profile.model_validate({**data, **extra})


async def _extract(
    fake: FakeLLMClient, episodes: list[Episode], old: Profile | None = None, *, item_checks: bool = True
) -> Profile:
    return await ProfileExtractor(llm=fake, item_checks=item_checks).aextract_from_episodes(
        episodes, owner_id="u1", owner_name="Mara", old_profile=old
    )


def _fields(item: Any) -> dict[str, Any]:
    fields: dict[str, Any] = item.model_dump(exclude_unset=True)
    return fields


def _sources(item: Any) -> dict[str, Any]:
    return {k: v for k, v in _fields(item).items() if k.startswith("source_ids")}


def _log_fields(caplog: pytest.LogCaptureFixture, prefix: str) -> list[dict[str, str]]:
    return [
        dict(_LOG_PAIR.findall(record.getMessage().removeprefix(prefix).strip()))
        for record in caplog.records
        if record.getMessage().startswith(prefix)
    ]


# ---------------------------------------------------------------- recording on INIT


async def test_init_records_every_narrative_holding_the_quote() -> None:
    fake = FakeLLMClient(
        responses=[
            _init(
                _item("Teaches violin in Ghent.", "说她在根特教小提琴"),
                _item("Lives by the sea.", "住在海边的小房子里"),
            )
        ]
    )
    episodes = [
        _episode("说她在根特教小提琴。", _TS, "e1"),
        _episode("又说她在根特教小提琴。住在海边的小房子里。", _TS + _DAY, "e2"),
        _episode("聊了天气。", _TS + 2 * _DAY, "e3"),
    ]

    profile = await _extract(fake, episodes)

    violin, sea = profile.explicit_info
    assert _sources(violin) == {"source_ids": ["e1", "e2"]}
    assert _sources(sea) == {"source_ids": ["e2"]}


async def test_without_ids_nothing_is_recorded_and_the_messages_are_the_same(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_source_scan(*_args: object) -> None:
        raise AssertionError("Quote checks without source IDs must stop after the first match.")

    replies = [
        _init(_item("Teaches violin in Ghent.", "说她在根特教小提琴")),
        _operations({"action": "add", "type": "explicit_info", "data": _item("Has a dog.", "家里新养了一条小狗")}),
    ]
    runs = []
    for ids in (False, True):
        fake = FakeLLMClient(responses=list(replies))
        with monkeypatch.context() as patch:
            if not ids:
                patch.setattr(_pending, "_item_hits", unexpected_source_scan)
            first = await _extract(fake, [_episode("说她在根特教小提琴。", _TS, "e1" if ids else None)])
            second = await _extract(
                fake,
                [_episode("家里新养了一条小狗。", _TS + _DAY, "e2" if ids else None)],
                Profile.model_validate(first.model_dump()),
            )
        runs.append(([call.messages for call in fake.calls], second))

    (messages_without, plain), (messages_with, sourced) = runs
    assert messages_with == messages_without
    assert [_sources(item) for item in plain.explicit_info] == [{}, {}]
    assert [_sources(item) for item in sourced.explicit_info] == [{"source_ids": ["e1"]}, {"source_ids": ["e2"]}]
    assert [item.description for item in sourced.explicit_info] == [item.description for item in plain.explicit_info]


async def test_a_hit_narrative_without_an_id_makes_the_sources_incomplete() -> None:
    fake = FakeLLMClient(responses=[_init(_item("Teaches violin in Ghent.", "说她在根特教小提琴"))])
    episodes = [_episode("说她在根特教小提琴。", _TS, "e1"), _episode("说她在根特教小提琴。", _TS + _DAY)]

    profile = await _extract(fake, episodes)

    assert _sources(profile.explicit_info[0]) == {"source_ids": ["e1"], "source_ids_incomplete": True}


async def test_with_the_checks_off_every_item_records_the_whole_batch() -> None:
    fake = FakeLLMClient(
        responses=[
            _init(_item("Teaches violin.", None)),
            _operations({"action": "add", "type": "explicit_info", "data": _item("Has a dog.", None)}),
        ]
    )
    first = await _extract(fake, [_episode("a", _TS, "e1"), _episode("b", _TS + 1, "e2")], item_checks=False)
    second = await _extract(fake, [_episode("c", _TS + _DAY, "e3")], first, item_checks=False)

    assert [_sources(item) for item in second.explicit_info] == [
        {"source_ids": ["e1", "e2"]},
        {"source_ids": ["e3"]},
    ]


async def test_the_model_cannot_set_sources_itself() -> None:
    item = _item("Teaches violin in Ghent.", "说她在根特教小提琴")
    fake = FakeLLMClient(responses=[_init(item)])

    profile = await _extract(fake, [_episode("说她在根特教小提琴。", _TS, "e1")])

    assert _sources(profile.explicit_info[0]) == {"source_ids": ["e1"]}


# ---------------------------------------------------------------- recording on UPDATE


def _old(**extra: Any) -> dict[str, Any]:
    return {
        "evidence": "2026-05-28: said she teaches violin",
        "description": "Teaches violin.",
        "category": "Identity",
    } | extra


async def test_a_rewrite_adds_the_new_quote_to_the_sources_it_had() -> None:
    fake = FakeLLMClient(
        responses=[
            _operations(
                {
                    "action": "update",
                    "type": "explicit_info",
                    "index": 0,
                    "data": _item("Teaches violin and cello.", "现在也开始教大提琴了"),
                }
            )
        ]
    )
    stored = _stored(_old(source_ids=["e1"], item_id="i1"))

    profile = await _extract(fake, [_episode("现在也开始教大提琴了。", _TS + _DAY, "e2")], stored)

    assert _fields(profile.explicit_info[0])["item_id"] == "i1"
    assert _sources(profile.explicit_info[0]) == {"source_ids": ["e1", "e2"]}


async def test_a_grounding_only_update_records_its_quote_else_the_new_days_else_the_batch() -> None:
    def update(evidence: str, quote: str | None = None) -> dict[str, Any]:
        data = _item("Teaches violin.", quote, evidence=evidence)
        return {"action": "update", "type": "explicit_info", "index": 0, "data": data}

    batch = [
        _episode("周末又去学校上了小提琴课。", _TS + 10 * _DAY, "e2"),  # 2026-06-07
        _episode("说学生越来越多了。很开心。", _TS + 11 * _DAY, "e3"),  # 2026-06-08
    ]
    cases = {
        "quote": (update("…; 2026-06-08: more students", "说学生越来越多了"), ["e1", "e3"]),
        "new day": (update("2026-05-28: said she teaches violin; 2026-06-07: taught again"), ["e1", "e2"]),
        "no day": (update("said she teaches violin, many times"), ["e1", "e2", "e3"]),
    }
    for name, (op, expected) in cases.items():
        fake = FakeLLMClient(responses=[_operations(op)])
        profile = await _extract(fake, batch, _stored(_old(source_ids=["e1"])))
        assert _sources(profile.explicit_info[0]) == {"source_ids": expected}, name


async def test_an_update_changing_neither_description_nor_grounding_adds_no_source() -> None:
    old = _old(source_ids=["e1"])
    data = {"evidence": old["evidence"], "description": old["description"], "category": "Work"}
    fake = FakeLLMClient(
        responses=[_operations({"action": "update", "type": "explicit_info", "index": 0, "data": data})]
    )

    profile = await _extract(fake, [_episode("聊了天气。", _TS + _DAY, "e2")], _stored(old))

    assert _fields(profile.explicit_info[0])["category"] == "Work"
    assert _sources(profile.explicit_info[0]) == {"source_ids": ["e1"]}


async def test_an_item_stored_without_sources_becomes_incomplete_once_updated() -> None:
    fake = FakeLLMClient(
        responses=[
            _operations(
                {
                    "action": "update",
                    "type": "explicit_info",
                    "index": 0,
                    "data": _item("Teaches violin and cello.", "现在也开始教大提琴了"),
                }
            )
        ]
    )

    profile = await _extract(fake, [_episode("现在也开始教大提琴了。", _TS + _DAY, "e2")], _stored(_old()))

    assert _sources(profile.explicit_info[0]) == {"source_ids": ["e2"], "source_ids_incomplete": True}


async def test_a_duplicate_add_gives_its_sources_to_the_item_kept() -> None:
    fake = FakeLLMClient(
        responses=[
            _operations(
                {"action": "add", "type": "explicit_info", "data": _item("Teaches violin.", "还在学校教小提琴课")}
            )
        ]
    )

    profile = await _extract(
        fake, [_episode("还在学校教小提琴课。", _TS + _DAY, "e2")], _stored(_old(source_ids=["e1"]))
    )

    assert len(profile.explicit_info) == 1
    assert _sources(profile.explicit_info[0]) == {"source_ids": ["e1", "e2"]}


async def test_sources_keep_the_newest_ids_past_the_cap_and_say_so() -> None:
    old = _old(source_ids=[f"old{i}" for i in range(MAX_SOURCES)])
    fake = FakeLLMClient(
        responses=[
            _operations(
                {
                    "action": "update",
                    "type": "explicit_info",
                    "index": 0,
                    "data": _item("Teaches violin and cello.", "现在也开始教大提琴了"),
                }
            )
        ]
    )

    profile = await _extract(fake, [_episode("现在也开始教大提琴了。", _TS + _DAY, "e2")], _stored(old))

    sources = _sources(profile.explicit_info[0])
    assert sources["source_ids"] == [f"old{i}" for i in range(1, MAX_SOURCES)] + ["e2"]
    assert sources["source_ids_incomplete"] is True


async def test_a_held_entry_records_its_sources_and_the_confirmed_item_takes_them() -> None:
    hobby = _item("Swims.", "今天下午去游泳了一个小时", category="Hobbies", pattern=True)
    fake = FakeLLMClient(
        responses=[
            _init(hobby),
            _operations(
                {
                    "action": "confirm",
                    "type": "explicit_info",
                    "pending": 0,
                    "data": _item("Swims.", "今天又去游泳了一个小时", category="Hobbies", pattern=True),
                }
            ),
        ]
    )

    first = await _extract(fake, [_episode("今天下午去游泳了一个小时。", _TS, "e1")])
    second = await _extract(fake, [_episode("今天又去游泳了一个小时。", _TS + 7 * _DAY, "e2")], first)

    assert first.explicit_info == []
    assert (first.model_extra or {})["pending"][0]["source_ids"] == ["e1"]
    assert _sources(second.explicit_info[0]) == {"source_ids": ["e1", "e2"]}
    assert "source_ids" not in str(fake.calls[1].messages)


# ---------------------------------------------------------------- COMPACT and REGROUP operations


def test_compact_operations_carry_the_sources_of_every_item_they_name() -> None:
    a = ExplicitInfoItem.model_validate({"description": "A.", "category": "c", "item_id": "a", "source_ids": ["e1"]})
    b = ExplicitInfoItem.model_validate({"description": "B.", "category": "c", "item_id": "b", "source_ids": ["e2"]})
    c = ExplicitInfoItem.model_validate({"description": "C.", "category": "c", "item_id": "c", "source_ids": ["e3"]})
    t = ImplicitTraitItem.model_validate({"description": "T.", "trait": "t", "item_id": "t", "source_ids": ["e4"]})
    ops: list[dict[str, Any]] = [
        {
            "action": "merge",
            "type": "explicit_info",
            "indices": [0, 1],
            "data": {"description": "A and B.", "category": "c"},
        },
        {
            "action": "split",
            "type": "explicit_info",
            "index": 2,
            "items": [{"description": "C1.", "category": "c"}, {"description": "C2.", "category": "c"}],
        },
        {
            "action": "move",
            "type": "implicit_traits",
            "index": 0,
            "data": {"description": "T as fact.", "category": "c"},
        },
    ]

    result = apply_compact_ops({"explicit_info": [a, b, c], "implicit_traits": [t]}, ops, source="compact")

    assert {item.description: _sources(item) for item in result["explicit_info"]} == {
        "A and B.": {"source_ids": ["e1", "e2"]},
        "C1.": {"source_ids": ["e3"]},
        "C2.": {"source_ids": ["e3"]},
        "T as fact.": {"source_ids": ["e4"]},
    }
    assert _fields(result["explicit_info"][0])["item_id"] == "a"
    assert "item_id" not in _fields(result["explicit_info"][2])


def test_a_merge_with_an_item_stored_without_sources_is_incomplete() -> None:
    a = ExplicitInfoItem.model_validate({"description": "A.", "category": "c", "source_ids": ["e1"]})
    b = ExplicitInfoItem.model_validate({"description": "B.", "category": "c"})
    ops = [
        {"action": "merge", "type": "explicit_info", "indices": [0, 1], "data": {"description": "AB.", "category": "c"}}
    ]

    (merged,) = apply_compact_ops({"explicit_info": [a, b]}, ops, source="compact")["explicit_info"]

    assert _sources(merged) == {"source_ids": ["e1"], "source_ids_incomplete": True}


# ---------------------------------------------------------------- drop_deleted_sources


def _cleanup_profile() -> Profile:
    return _stored(
        {"description": "Only from e1.", "category": "c", "source_ids": ["e1"], "item_id": "1"},
        {"description": "From e1 and e2.", "category": "c", "source_ids": ["e1", "e2"], "item_id": "2"},
        {"description": "From e3.", "category": "c", "source_ids": ["e3"], "item_id": "3"},
        {"description": "Stored before ids.", "category": "c", "item_id": "4"},
        {"description": "Capped, only e1 left.", "category": "c", "source_ids": ["e1"], "source_ids_incomplete": True},
        {"description": "Inferred e1.", "category": "c", "source_ids": ["e1"], "source_ids_inferred": True},
        pending=[
            {
                "description": "Swims.",
                "category": "Hobbies",
                "bucket": "explicit_info",
                "observed_at": _TS,
                "source_ids": ["e1"],
            },
            {
                "description": "Runs.",
                "category": "Hobbies",
                "bucket": "explicit_info",
                "observed_at": _TS,
                "source_ids": ["e3"],
            },
            {"description": "Old.", "category": "Hobbies", "bucket": "explicit_info", "observed_at": _TS},
        ],
        do_not_record=[{"topic": "health", "observed_at": _TS}],
    )


def test_drop_deleted_sources_removes_only_what_came_from_deleted_episodes_alone(
    caplog: pytest.LogCaptureFixture,
) -> None:
    stored = _cleanup_profile()
    before = stored.model_dump()
    caplog.set_level(logging.INFO, logger="everalgo.user_memory.profile")

    result = drop_deleted_sources(stored, ["e1", "e9"])

    assert isinstance(result, SourceCleanup)
    assert [item.description for item in result.removed] == ["Only from e1."]
    assert {item.description: _sources(item) for item in result.lost} == {
        "From e1 and e2.": {"source_ids": ["e2"], "source_ids_lost": True},
        "Capped, only e1 left.": {"source_ids": [], "source_ids_incomplete": True, "source_ids_lost": True},
        "Inferred e1.": {"source_ids": [], "source_ids_inferred": True, "source_ids_lost": True},
    }
    assert [item.description for item in result.unsourced] == ["Stored before ids."]
    kept = result.profile
    assert [item.description for item in kept.explicit_info] == [
        "From e1 and e2.",
        "From e3.",
        "Stored before ids.",
        "Capped, only e1 left.",
        "Inferred e1.",
    ]
    assert _fields(kept.explicit_info[0])["item_id"] == "2"
    assert kept.summary == "From e1 and e2."
    assert kept.timestamp == _TS
    extra = kept.model_extra or {}
    assert [entry["description"] for entry in extra["pending"]] == ["Runs.", "Old."]
    assert result.pending_dropped == 1
    assert extra["do_not_record"] == [{"topic": "health", "observed_at": _TS}]
    assert stored.model_dump() == before
    assert _log_fields(caplog, "profile sources dropped:") == [
        {"deleted": "2", "removed": "1", "lost": "3", "unsourced": "1", "pending_dropped": "1"}
    ]


def test_drop_deleted_sources_with_nothing_deleted_changes_nothing() -> None:
    stored = _cleanup_profile()

    result = drop_deleted_sources(stored, [])

    assert result.removed == result.lost == []
    assert [_fields(i) for i in result.profile.explicit_info] == [_fields(i) for i in stored.explicit_info]
    assert result.profile.model_extra == stored.model_extra


async def test_a_profile_built_with_ids_loses_exactly_the_deleted_batch() -> None:
    fake = FakeLLMClient(
        responses=[
            _init(_item("Teaches violin in Ghent.", "说她在根特教小提琴")),
            _operations(
                {"action": "add", "type": "explicit_info", "data": _item("Has a dog.", "家里新养了一条小狗")},
                {
                    "action": "update",
                    "type": "explicit_info",
                    "index": 0,
                    "data": _item("Teaches violin and cello in Ghent.", "现在也开始教大提琴了"),
                },
            ),
        ]
    )
    first = await _extract(fake, [_episode("说她在根特教小提琴。", _TS, "e1")])
    second = await _extract(fake, [_episode("家里新养了一条小狗。现在也开始教大提琴了。", _TS + _DAY, "e2")], first)

    result = drop_deleted_sources(second, ["e2"])

    assert [item.description for item in result.removed] == ["Has a dog."]
    assert [(item.description, _sources(item)) for item in result.profile.explicit_info] == [
        ("Teaches violin and cello in Ghent.", {"source_ids": ["e1"], "source_ids_lost": True})
    ]


# ---------------------------------------------------------------- infer_sources


def test_infer_sources_reads_the_days_the_grounding_names_and_the_observed_day() -> None:
    stored = _stored(
        {"description": "Named days.", "category": "c", "evidence": "2026-05-29: said; 2026/5/30: again"},
        {"description": "Observed day only.", "category": "c", "evidence": "said", "observed_at": _TS + 3 * _DAY},
        {"description": "No match.", "category": "c", "evidence": "2025-01-01: said"},
        {"description": "Already sourced.", "category": "c", "evidence": "2026-05-29: said", "source_ids": ["x"]},
        pending=[
            {"description": "Swims.", "category": "Hobbies", "bucket": "explicit_info", "observed_at": _TS + 3 * _DAY}
        ],
    )
    episodes = [
        _episode("a", _TS + _DAY, "d29"),
        _episode("b", _TS + 2 * _DAY, "d30"),
        _episode("c", _TS + 3 * _DAY, "d31"),
        _episode("no id", _TS + _DAY),
    ]

    profile = infer_sources(stored, episodes)

    assert [_sources(item) for item in profile.explicit_info] == [
        {"source_ids": ["d29", "d30"], "source_ids_inferred": True},
        {"source_ids": ["d31"], "source_ids_inferred": True},
        {},
        {"source_ids": ["x"]},
    ]
    assert (profile.model_extra or {})["pending"][0]["source_ids"] == ["d31"]
    assert "source_ids" not in stored.explicit_info[0].model_dump()


def test_infer_sources_reads_days_in_the_zone_given_and_caps_the_ids() -> None:
    tz = timezone(timedelta(hours=8))
    stored = _stored({"description": "Busy day.", "category": "c", "evidence": "2026-05-29: said"})
    # 2026-05-28 20:00 UTC is 2026-05-29 04:00 at UTC+8.
    late = int(datetime(2026, 5, 28, 20, tzinfo=UTC).timestamp() * 1000)
    episodes = [_episode(str(i), late + i, f"e{i}") for i in range(MAX_SOURCES + 2)]

    in_utc = infer_sources(stored, episodes)
    in_tz = infer_sources(stored, episodes, tz=tz)

    assert _sources(in_utc.explicit_info[0]) == {}
    sources = _sources(in_tz.explicit_info[0])
    assert sources["source_ids"] == [f"e{i}" for i in range(2, MAX_SOURCES + 2)]
    assert sources["source_ids_incomplete"] is True


def test_an_inferred_item_is_never_removed_outright() -> None:
    stored = infer_sources(
        _stored({"description": "Named day.", "category": "c", "evidence": "2026-05-29: said"}),
        [_episode("a", _TS + _DAY, "d29")],
    )

    result = drop_deleted_sources(stored, ["d29"])

    assert result.removed == []
    assert [item.description for item in result.lost] == ["Named day."]


async def test_confirming_an_entry_held_without_sources_is_incomplete() -> None:
    held = {"description": "Swims.", "category": "Hobbies", "bucket": "explicit_info", "observed_at": _TS}
    fake = FakeLLMClient(
        responses=[
            _operations(
                {
                    "action": "confirm",
                    "type": "explicit_info",
                    "pending": 0,
                    "data": _item("Swims.", "今天又去游泳了一个小时", category="Hobbies", pattern=True),
                }
            )
        ]
    )

    profile = await _extract(
        fake, [_episode("今天又去游泳了一个小时。", _TS + 7 * _DAY, "e2")], _stored(pending=[held])
    )

    assert _sources(profile.explicit_info[0]) == {"source_ids": ["e2"], "source_ids_incomplete": True}
