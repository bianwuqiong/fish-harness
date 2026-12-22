"""Offline quality tests for Sleep-Time hygiene, dedup, profile rewrite, and compaction."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Sequence

import pytest

from fish_harness.app import (
    FishHarnessApp,
    _filter_trivial_profile_bullets,
    _is_trivial_claim,
    _is_trivial_profile_bullet,
    _merge_profile_summary,
    _normalize_fact_key,
)
from fish_harness.config import HarnessConfig
from fish_harness.engine.sleep_time import (
    ConsolidationPayload,
    ExtractedClaim,
    ProfileRefreshNote,
    is_substantive_transcript,
)
from fish_harness.types import (
    InboundEvent,
    LLMMessage,
    LLMResponse,
    LLMUsage,
    MediaAttachment,
    PeerBotInfo,
    SessionEvent,
    SessionKey,
)

BOT_QQ = "100001"
OWNER_QQ = "200001"
GROUP_ID = "300001"
OTHER_GROUP_ID = "300002"
PEER_BOT_QQ = "400001"
HUMAN_A = "500001"
HUMAN_B = "500002"


def _make_cfg(tmp_path: Path, **overrides: Any) -> HarnessConfig:
    defaults: dict[str, Any] = {
        "data_dir": tmp_path / "data",
        "bot_qq": BOT_QQ,
        "owner_qq": OWNER_QQ,
        "nickname": "小鱼",
        "alias_names": ["小鱼"],
        "allowed_group_ids": [GROUP_ID, OTHER_GROUP_ID],
        "peer_bots": [PeerBotInfo(group_id=GROUP_ID, qq=PEER_BOT_QQ, nickname="PeerBot")],
        "outbound_enabled": False,
        "sleep_time_idle_seconds": 0.0,
    }
    defaults.update(overrides)
    return HarnessConfig(**defaults)


def _make_inbound(
    *,
    msg_id: str,
    sender_id: str = HUMAN_A,
    sender_name: str = "Alice",
    sender_role: str = "human",
    text: str = "",
    chat_id: str = GROUP_ID,
    attachments: Sequence[MediaAttachment] = (),
    timestamp: float | None = None,
) -> InboundEvent:
    return InboundEvent(
        event_id=f"ev_{msg_id}",
        msg_id=msg_id,
        session_key=SessionKey(chat_type="group", chat_id=chat_id),
        sender_id=sender_id,
        sender_name=sender_name,
        sender_role=sender_role,  # type: ignore[arg-type]
        timestamp=time.time() if timestamp is None else timestamp,
        text=text,
        attachments=list(attachments),
    )


class _ScriptedSleepProvider:
    def __init__(self, responses: list[str | LLMResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def chat(self, messages: Sequence[LLMMessage], **kwargs: Any) -> LLMResponse:
        self.calls.append({"messages": list(messages), "kwargs": dict(kwargs)})
        if not self._responses:
            raise AssertionError("Unexpected extra LLM call")
        item = self._responses.pop(0)
        if isinstance(item, LLMResponse):
            return item
        return LLMResponse(
            content=item,
            finish_reason="stop",
            usage=LLMUsage(prompt_tokens=120, completion_tokens=40),
        )


def test_unit_fact_key_trivial_claim_bullet_and_near_dup_merge() -> None:
    # _normalize_fact_key
    assert _normalize_fact_key("  Coffee / Pref! ") == "coffee_pref"
    assert _normalize_fact_key("游戏偏好：RPG") == "游戏偏好_rpg"
    assert _normalize_fact_key("___---___") == "misc"
    assert _normalize_fact_key("") == "misc"
    long_key = _normalize_fact_key("a" * 60 + "!")
    assert len(long_key) == 48

    # _is_trivial_claim upgrades
    assert _is_trivial_claim("hobby", "Alice 喜欢喝手冲浅烘咖啡", confidence=0.54) is True
    assert _is_trivial_claim("hobby", "Alice 喜欢喝手冲浅烘咖啡", confidence=0.55) is False
    assert _is_trivial_claim("summary", "该对话无可提取的实质信息") is True
    assert _is_trivial_claim("summary", "群友闲聊无实质内容") is True
    assert _is_trivial_claim("summary", "目前暂无有效信息") is True
    assert _is_trivial_claim("advice", "小鱼建议大家早点休息", subject_uid="", bot_nickname="小鱼") is True
    assert _is_trivial_claim("advice", "小鱼随后解释了原因", subject_uid="user_uid", bot_nickname="小鱼") is True
    # Attributed human statement is preserved even if it mentions the bot nickname.
    assert _is_trivial_claim("advice", "小鱼建议大家早点休息", subject_uid=HUMAN_A, bot_nickname="小鱼") is False
    # Backward compatibility with 2-arg calls
    assert _is_trivial_claim("k", "") is True
    assert _is_trivial_claim("k", "user_uid") is True
    assert _is_trivial_claim("k", "lyria4") is True
    assert _is_trivial_claim("k", "短") is True
    assert _is_trivial_claim("coffee", "Alice 喜欢喝手冲浅烘咖啡") is False

    # _is_trivial_profile_bullet & _filter_trivial_profile_bullets
    assert _is_trivial_profile_bullet("- 在群聊中简短回应“好的”") is True
    assert _is_trivial_profile_bullet("- 引用一张图片并评论") is True
    assert _is_trivial_profile_bullet("- 在群聊中转发图片并询问来源") is True
    assert _is_trivial_profile_bullet("- 仅发送了一个滑稽表情") is True
    assert _is_trivial_profile_bullet("- 跟风参与群里的复读刷屏") is True
    assert _is_trivial_profile_bullet("- 只发了一个表情包") is True
    durable_bullets = [
        "- 喜欢玩鸣潮和艾尔登法环",
        "- 正在准备计算机考研复习",
        "- 在后端团队做 Rust 和 Go 开发",
        "- 研究大模型强化学习与推理优化",
        "- 计划暑假去日本北海道旅游",
        "- 常用 VS Code 和 Codex 工具",
        "- 认为浅烘耶加雪菲更好喝",
    ]
    for bullet in durable_bullets:
        assert _is_trivial_profile_bullet(bullet) is False
    filtered = _filter_trivial_profile_bullets("\n".join(["- 仅发送了一个动态表情", *durable_bullets]))
    assert "表情" not in filtered
    for bullet in durable_bullets:
        assert bullet in filtered

    # Near-duplicate collapse keeps latest phrasing, but preserves distinct numbered bullets!
    merged, _ = _merge_profile_summary(
        "- 平时非常喜欢喝浅烘耶加雪菲手冲咖啡豆",
        "- 平时非常喜欢喝浅烘耶加雪菲手冲咖啡豆子",
    )
    assert merged == "- 平时非常喜欢喝浅烘耶加雪菲手冲咖啡豆子"

    numbered = ""
    for i in range(18):
        numbered, _ = _merge_profile_summary(
            numbered, f"喜欢第{i}种风格的手冲豆子", max_chars=260, max_bullets=6
        )
    assert len(numbered) <= 260
    assert "第17种" in numbered
    assert "第0种" not in numbered


@pytest.mark.asyncio
async def test_pure_emoji_and_qq_face_batch_skipped_pre_llm(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    provider = _ScriptedSleepProvider([])
    app = FishHarnessApp(
        cfg,
        enable_onebot=False,
        enable_sleep_time=False,
        provider=provider,  # type: ignore[arg-type]
    )
    try:
        sk = SessionKey(chat_type="group", chat_id=GROUP_ID)
        sticker = MediaAttachment(media_id="stk_1", kind="sticker", mime_type="image/png", caption="emoji")
        app.event_store.append(
            SessionEvent(
                session_key=sk,
                kind="inbound_batch",
                timestamp=time.time() - 60.0,
                payload={
                    "events": [
                        _make_inbound(msg_id="m_face_1", text="[QQ表情#484]").model_dump(),
                        _make_inbound(msg_id="m_stk_2", text="", attachments=[sticker]).model_dump(),
                    ]
                },
            )
        )
        assert is_substantive_transcript(json.dumps({"role": "human", "uid": HUMAN_A, "text": "[QQ表情#484]"})) is False
        assert is_substantive_transcript(json.dumps({"role": "human", "uid": HUMAN_A, "text": "收到"})) is True

        res = await app.run_sleep_time_now(session_key=sk.canonical)
        assert res["consolidated"] is False
        assert res["episodes_added"] == 0
        assert provider.calls == []
        assert app.sleep_time_daemon._last_consolidated_seq.get(sk.canonical, 0) > 0
        assert app.memory_engine.list_episodes(session_key=sk) == []
    finally:
        await app.stop()


@pytest.mark.asyncio
async def test_explicit_skip_produces_zero_writes_and_empty_json_raises(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    provider = _ScriptedSleepProvider([json.dumps({"skip": True})])
    app = FishHarnessApp(
        cfg,
        enable_onebot=False,
        enable_sleep_time=False,
        provider=provider,  # type: ignore[arg-type]
    )
    try:
        # Empty JSON object "{}" MUST still raise ValueError.
        with pytest.raises(ValueError):
            app.sleep_time_daemon._parse_payload("{}")

        sk = SessionKey(chat_type="group", chat_id=GROUP_ID)
        app.event_store.append(
            SessionEvent(
                session_key=sk,
                kind="inbound_batch",
                timestamp=time.time() - 60.0,
                payload={"events": [_make_inbound(msg_id="m_skip_1", text="666").model_dump()]},
            )
        )
        res = await app.run_sleep_time_now(session_key=sk.canonical)
        assert res["consolidated"] is True
        assert res["claims_added"] == 0
        assert res["profiles_updated_count"] == 0
        assert res["episodes_added"] == 0
        assert app.memory_engine.list_episodes(session_key=sk) == []
    finally:
        await app.stop()


@pytest.mark.asyncio
async def test_existing_session_profiles_injection_is_scoped_and_filtered(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    provider = _ScriptedSleepProvider([json.dumps({"skip": True})])
    app = FishHarnessApp(
        cfg,
        enable_onebot=False,
        enable_sleep_time=False,
        provider=provider,  # type: ignore[arg-type]
    )
    try:
        sk = SessionKey(chat_type="group", chat_id=GROUP_ID)
        other_sk = SessionKey(chat_type="group", chat_id=OTHER_GROUP_ID)

        # HUMAN_A has distinct profiles in GROUP_ID vs OTHER_GROUP_ID.
        app.memory_engine.upsert_person_profile(
            person_id="pid_a",
            session_key=sk,
            user_id=HUMAN_A,
            canonical_name="Alice",
            profile_text="- 本群画像：喜欢浅烘咖啡",
        )
        app.memory_engine.upsert_person_profile(
            person_id="pid_a",
            session_key=other_sk,
            user_id=HUMAN_A,
            canonical_name="Alice",
            profile_text="- 别群秘密画像：不应泄露",
        )
        # HUMAN_B has manual_override -> must be excluded from prompt injection.
        app.memory_engine.upsert_person_profile(
            person_id="pid_b",
            session_key=sk,
            user_id=HUMAN_B,
            canonical_name="Bob",
            profile_text="- 原始画像不应注入",
            manual_override="- 管理员锁定画像",
        )
        # Peer bot -> must be excluded.
        app.memory_engine.upsert_person_profile(
            person_id="pid_peer",
            session_key=sk,
            user_id=PEER_BOT_QQ,
            canonical_name="PeerBot",
            profile_text="- 同群机器人画像",
        )

        app.event_store.append(
            SessionEvent(
                session_key=sk,
                kind="inbound_batch",
                timestamp=time.time() - 60.0,
                payload={
                    "events": [
                        _make_inbound(msg_id="m_p1", sender_id=HUMAN_A, text="今天又煮了耶加雪菲").model_dump(),
                        _make_inbound(msg_id="m_p2", sender_id=HUMAN_B, sender_name="Bob", text="好香").model_dump(),
                        _make_inbound(
                            msg_id="m_p3",
                            sender_id=PEER_BOT_QQ,
                            sender_name="PeerBot",
                            sender_role="peer_bot",
                            text="我闻不到",
                        ).model_dump(),
                    ]
                },
            )
        )

        await app.run_sleep_time_now(session_key=sk.canonical)
        assert len(provider.calls) == 1
        msgs = provider.calls[0]["messages"]
        sys_content = str(msgs[0].content)
        usr_content = str(msgs[-1].content)

        assert "<existing_session_profiles>" in sys_content
        assert "本群画像：喜欢浅烘咖啡" in sys_content
        assert "别群秘密画像：不应泄露" not in sys_content
        assert "原始画像不应注入" not in sys_content
        assert "管理员锁定画像" not in sys_content
        assert "同群机器人画像" not in sys_content
        assert usr_content.startswith(f"会话 {sk.canonical} 近期记录如下，请提取 JSON：\n\n")
    finally:
        await app.stop()


@pytest.mark.asyncio
async def test_save_consolidation_profile_summary_safety_and_claim_filters(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    app = FishHarnessApp(
        cfg,
        enable_onebot=False,
        enable_sleep_time=False,
        provider=_ScriptedSleepProvider([]),  # type: ignore[arg-type]
    )
    try:
        sk = SessionKey(chat_type="group", chat_id=GROUP_ID)
        # Seed HUMAN_A profile and HUMAN_B manual_override profile.
        app.memory_engine.upsert_person_profile(
            person_id="pid_a",
            session_key=sk,
            user_id=HUMAN_A,
            canonical_name="Alice",
            profile_text="- 旧特征：喜欢爬山",
        )
        app.memory_engine.upsert_person_profile(
            person_id="pid_b",
            session_key=sk,
            user_id=HUMAN_B,
            canonical_name="Bob",
            profile_text="- 管理员维护的原始文本",
            manual_override="- 禁止自动覆盖",
        )
        ev = SessionEvent(
            session_key=sk,
            seq=1,
            kind="inbound_batch",
            timestamp=time.time(),
            payload={"events": [_make_inbound(msg_id="m_c1", text="讨论一下").model_dump()]},
        )

        # 1) Full rewrite + non-owner ownership strip + trivial bullet filter + claim filters.
        payload = ConsolidationPayload(
            episode_title="咖啡与Rust",
            episode_summary="Alice 分享了近期兴趣。",
            claims=[
                ExtractedClaim(
                    scope_type="person",
                    fact_key="Tech Stack!",
                    value_text="Alice 平时用 Rust 写命令行工具",
                    subject_uid=HUMAN_A,
                    confidence=0.85,
                ),
                ExtractedClaim(
                    scope_type="person",
                    fact_key="weak_claim",
                    value_text="Alice 可能今天有点困了",
                    subject_uid=HUMAN_A,
                    confidence=0.45,
                ),
                ExtractedClaim(
                    scope_type="session",
                    fact_key="empty",
                    value_text="无可提取的实质信息",
                    subject_uid="",
                    confidence=0.9,
                ),
                ExtractedClaim(
                    scope_type="session",
                    fact_key="self_echo",
                    value_text="小鱼建议大家早点休息保持作息",
                    subject_uid="",
                    confidence=0.9,
                ),
            ],
            profile_updates=[
                ProfileRefreshNote(
                    user_id=HUMAN_A,
                    canonical_name="Alice",
                    profile_summary=(
                        "- 喜欢手冲浅烘咖啡和爬山\n"
                        "- 平时用 Rust 写命令行工具\n"
                        "- Alice是小鱼的主人\n"
                        "- 在群聊中简短回应“收到”"
                    ),
                ),
                ProfileRefreshNote(
                    user_id=HUMAN_B,
                    canonical_name="Bob",
                    add_aliases=["小博"],
                    profile_summary="- 试图覆盖管理员锁定的画像",
                ),
            ],
        )
        stats = await app._save_consolidation(sk, payload, [ev])
        assert stats["claims_added"] == 1
        assert stats["profiles_updated_count"] == 2
        assert stats["episodes_added"] == 1

        row = app.db.connect().execute(
            "SELECT fact_key, content FROM memory_entries WHERE source = 'sleep_time'"
        ).fetchone()
        assert row is not None
        assert str(row["fact_key"]) == "tech_stack"

        prof_a = app.memory_engine.get_session_profile_by_id(sk, "pid_a")
        assert prof_a is not None
        assert "Rust" in prof_a["profile_text"]
        assert "旧特征" not in prof_a["profile_text"]  # Full rewrite replaced old summary
        assert "主人" not in prof_a["profile_text"]
        assert "简短回应" not in prof_a["profile_text"]

        prof_b = app.memory_engine.get_session_profile_by_id(sk, "pid_b")
        assert prof_b is not None
        assert prof_b["profile_text"] == "- 管理员维护的原始文本"
        assert prof_b["manual_override"] == "- 禁止自动覆盖"
        assert "小博" in prof_b["aliases"]

        # 2) Safety floor prevents wiping non-empty profile + meta-empty episode skipped.
        wipe_payload = ConsolidationPayload(
            episode_title="群聊",
            episode_summary="本段对话无实质内容",
            profile_updates=[
                ProfileRefreshNote(
                    user_id=HUMAN_A,
                    canonical_name="Alice",
                    profile_summary="- Alice是小鱼的主人\n- 仅发送了一个表情",
                )
            ],
        )
        wipe_stats = await app._save_consolidation(sk, wipe_payload, [ev])
        assert wipe_stats["claims_added"] == 0
        assert wipe_stats["profiles_updated_count"] == 0
        assert wipe_stats["episodes_added"] == 0
        prof_a_after = app.memory_engine.get_session_profile_by_id(sk, "pid_a")
        assert prof_a_after is not None
        assert prof_a_after["profile_text"] == prof_a["profile_text"]
    finally:
        await app.stop()


@pytest.mark.asyncio
async def test_memory_dedup_sleep_time_and_bitemporal_superseding(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    app = FishHarnessApp(
        cfg,
        enable_onebot=False,
        enable_sleep_time=False,
        provider=_ScriptedSleepProvider([]),  # type: ignore[arg-type]
    )
    try:
        sk = SessionKey(chat_type="group", chat_id=GROUP_ID)
        me = app.memory_engine
        pin = me.add_pinned_fact(sk, "Alice 通常凌晨 1 点睡觉", alias="sleep_habit")

        r1 = await me.upsert_fact_async(
            content="Alice 通常凌晨两点左右才睡觉",
            session_key=sk,
            person_id="pid_a",
            scope_type="person",
            scope_id="pid_a",
            fact_key="sleep_habit",
            source="sleep_time",
            confidence=0.70,
            dedup_sleep_time=True,
        )
        assert r1["deduped"] is False
        assert r1["superseded_count"] == 0

        # Exact duplicate refreshes in place and keeps max confidence.
        r2 = await me.upsert_fact_async(
            content="Alice 通常凌晨两点左右才睡觉",
            session_key=sk,
            person_id="pid_a",
            scope_type="person",
            scope_id="pid_a",
            fact_key="sleep_habit",
            source="sleep_time",
            confidence=0.90,
            dedup_sleep_time=True,
        )
        assert r2["deduped"] is True
        assert r2["entry_id"] == r1["entry_id"]

        # Near-duplicate refreshes in place without creating a second row.
        r3 = await me.upsert_fact_async(
            content="Alice 通常凌晨两点左右才睡觉啦",
            session_key=sk,
            person_id="pid_a",
            scope_type="person",
            scope_id="pid_a",
            fact_key="sleep_habit",
            source="sleep_time",
            confidence=0.80,
            dedup_sleep_time=True,
        )
        assert r3["deduped"] is True
        assert r3["entry_id"] == r1["entry_id"]
        conf = app.db.connect().execute(
            "SELECT confidence FROM memory_entries WHERE entry_id = ?", (r1["entry_id"],)
        ).fetchone()[0]
        assert float(conf) == pytest.approx(0.90)

        # Updated mutable key supersedes prior sleep_time row bi-temporally.
        r4 = await me.upsert_fact_async(
            content="Alice 现在改成晚上十一点准时睡觉",
            session_key=sk,
            person_id="pid_a",
            scope_type="person",
            scope_id="pid_a",
            fact_key="sleep_habit",
            source="sleep_time",
            confidence=0.92,
            dedup_sleep_time=True,
        )
        assert r4["deduped"] is False
        assert r4["superseded_count"] == 1
        assert r4["entry_id"] != r1["entry_id"]

        old_row = app.db.connect().execute(
            "SELECT valid_to FROM memory_entries WHERE entry_id = ?", (r1["entry_id"],)
        ).fetchone()
        assert old_row["valid_to"] is not None
        old_fts = app.db.connect().execute(
            "SELECT 1 FROM memory_fts WHERE entry_id = ?", (r1["entry_id"],)
        ).fetchone()
        assert old_fts is None

        # Same check for schedule_or_exam.
        s1 = me.upsert_fact(
            content="Bob 下周一有高数期中考试",
            session_key=sk,
            person_id="pid_b",
            scope_type="person",
            scope_id="pid_b",
            fact_key="schedule_or_exam",
            source="sleep_time",
            confidence=0.85,
            dedup_sleep_time=True,
        )
        s2 = me.upsert_fact(
            content="Bob 的高数期中考试改到下周三下午",
            session_key=sk,
            person_id="pid_b",
            scope_type="person",
            scope_id="pid_b",
            fact_key="schedule_or_exam",
            source="sleep_time",
            confidence=0.88,
            dedup_sleep_time=True,
        )
        assert s2["superseded_count"] == 1
        assert s2["entry_id"] != s1["entry_id"]

        # Pinned fact MUST remain completely untouched!
        active_pins = me.list_pinned_facts(sk, active_only=True)
        assert [p.fact_id for p in active_pins] == [pin.fact_id]
        pin_entry = app.db.connect().execute(
            "SELECT is_retracted, valid_to FROM memory_entries WHERE entry_id = ?",
            (f"pin_entry:{pin.fact_id}",),
        ).fetchone()
        assert int(pin_entry["is_retracted"]) == 0
        assert pin_entry["valid_to"] is None
    finally:
        await app.stop()


@pytest.mark.asyncio
async def test_compact_session_profiles_end_to_end(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)

    class _CompactionProvider:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        async def chat(self, messages: Sequence[LLMMessage], **kwargs: Any) -> LLMResponse:
            self.calls.append({"messages": list(messages), "kwargs": dict(kwargs)})
            user_text = str(messages[-1].content)
            if f"uid={HUMAN_A}" in user_text:
                body = {
                    "profile_summary": (
                        "- 喜欢手冲浅烘耶加雪菲咖啡\n"
                        "- 主力开发语言为 Rust 和 Python\n"
                        "- Alice是小鱼的主人\n"
                        "- 仅发送了一个表情包"
                    )
                }
            elif "uid=500003" in user_text:
                body = {"profile_summary": "- 短"}
            else:
                raise AssertionError(f"Unexpected compaction call for: {user_text}")
            return LLMResponse(
                content=json.dumps(body, ensure_ascii=False),
                finish_reason="stop",
                usage=LLMUsage(prompt_tokens=120, completion_tokens=40),
            )

    # Only HUMAN_A (bloated) and 500003 (safety-floor trigger) should call the LLM.
    provider = _CompactionProvider()
    app = FishHarnessApp(
        cfg,
        enable_onebot=False,
        enable_sleep_time=False,
        provider=provider,  # type: ignore[arg-type]
    )
    try:
        sk = SessionKey(chat_type="group", chat_id=GROUP_ID)
        bloated = "\n".join(
            [
                "- 平时非常喜欢手冲浅烘耶加雪菲咖啡豆并经常研究萃取温度与研磨度参数",
                "- 平时非常喜欢喝浅烘耶加雪菲手冲咖啡豆，对果酸风味有稳定偏好",
                "- 主力开发语言为 Rust 和 Python，经常维护命令行与异步服务项目",
                "- 在群聊中简短回应过几次晚安和谢谢，偶尔也发一些日常表情图片",
                "- 经常在深夜调试代码和文档，也喜欢周末去公园慢跑和散步放松",
            ]
        )
        assert len(bloated) >= 120

        # Ensure deterministic updated_at ordering: HUMAN_A first, then HUMAN_C (safety floor).
        app.memory_engine.upsert_person_profile(
            person_id="pid_c",
            session_key=sk,
            user_id="500003",
            canonical_name="Carol",
            profile_text="长期研究计算机视觉、强化学习与机器人控制，并在高校实验室担任研究生助教。" * 4,
        )
        app.memory_engine.upsert_person_profile(
            person_id="pid_b",
            session_key=sk,
            user_id=HUMAN_B,
            canonical_name="Bob",
            profile_text="很长的原始画像内容。" * 25,
            manual_override="- 管理员锁定内容",
        )
        app.memory_engine.upsert_person_profile(
            person_id="pid_peer",
            session_key=sk,
            user_id=PEER_BOT_QQ,
            canonical_name="PeerBot",
            profile_text="机器人画像内容。" * 25,
        )
        app.memory_engine.upsert_person_profile(
            person_id="pid_short",
            session_key=sk,
            user_id="500004",
            canonical_name="Dave",
            profile_text="- 喜欢羽毛球",
        )
        app.memory_engine.upsert_person_profile(
            person_id="pid_a",
            session_key=sk,
            user_id=HUMAN_A,
            canonical_name="Alice",
            profile_text=bloated,
        )

        report = await app.compact_session_profiles(sk, min_chars=120)
        assert report["session_key"] == sk.canonical
        assert report["compacted"] == 1
        assert report["skipped"] == 4
        assert len(provider.calls) == 2

        by_uid = {d["user_id"]: d for d in report["details"]}
        assert by_uid[HUMAN_A]["status"] == "compacted"
        assert by_uid[HUMAN_A]["after_chars"] < by_uid[HUMAN_A]["before_chars"]
        assert by_uid[HUMAN_B]["reason"] == "manual_override"
        assert by_uid[PEER_BOT_QQ]["reason"] == "excluded_bot"
        assert by_uid["500004"]["reason"] == "below_min_chars"
        assert by_uid["500003"]["reason"] == "safety_floor"

        prof_a = app.memory_engine.get_session_profile_by_id(sk, "pid_a")
        assert prof_a is not None
        assert prof_a["source_note"] == "profile_compaction"
        assert "主人" not in prof_a["profile_text"]
        assert "表情" not in prof_a["profile_text"]
        assert "Rust" in prof_a["profile_text"]

        prof_c = app.memory_engine.get_session_profile_by_id(sk, "pid_c")
        assert prof_c is not None
        assert "计算机视觉" in prof_c["profile_text"]
    finally:
        await app.stop()
