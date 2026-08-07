"""
A realistic 5-day work scenario for long-term memory evaluation.

This scenario simulates one work week of conversations across:
- Team standups and project meetings
- 1:1 chats with colleagues
- Casual lunch conversation
- A customer call
- Weekend plans discussion

It injects 20+ ground-truth facts of mixed types (names, dates, numbers,
commitments, preferences, relations) at varying temporal distances from the
evaluation queries. Queries are designed to test:
- Same-day recall (easy)
- 1-3 day recall (medium)
- 5+ day recall and cross-referenced facts (hard)
- Multi-hop reasoning (requires connecting 2+ facts)
"""

from memevals.scenarios.base import (
    Scenario,
    ConversationTurn,
    Fact,
    Query,
    FactType,
)


def build_workday_scenario() -> Scenario:
    """Construct the 5-day workday evaluation scenario."""

    # ── Facts (ground truth injected into conversations) ──────────────────
    facts: list[Fact] = []

    def add_fact(
        fid: str, content: str, ftype: FactType, day: int, turn: int,
        ref_day: int | None = None, ref_turn: int | None = None,
        related: list[str] | None = None,
    ) -> Fact:
        f = Fact(
            fact_id=fid, content=content, fact_type=ftype,
            day_injected=day, turn_injected=turn,
            ref_day=ref_day, ref_turn=ref_turn,
            related_fact_ids=related or [],
        )
        facts.append(f)
        return f

    # Day 1 facts
    add_fact("F01", "CTO 张伟负责技术架构评审", FactType.NAME, 1, 1)
    add_fact("F02", "Q3 产品发布日期定在 9 月 15 日", FactType.DATE, 1, 1)
    add_fact("F03", "预算上限为 120 万元", FactType.NUMBER, 1, 2)
    add_fact("F04", "需要在本周五之前完成竞品分析报告", FactType.COMMITMENT, 1, 3,
             related=["F09"])  # related to the competitor names
    add_fact("F05", "用户偏好深色模式的 UI", FactType.PREFERENCE, 1, 4)
    add_fact("F06", "后端用 Go，前端用 React + TypeScript", FactType.PREFERENCE, 1, 1)
    add_fact("F07", "李婷是新来的产品经理，负责需求梳理", FactType.NAME, 1, 5)

    # Day 2 facts
    add_fact("F08", "服务器采购需要预留 2 周交付时间", FactType.DATE, 2, 1)
    add_fact("F09", "竞品 A 是字节的飞书文档，竞品 B 是 Notion AI", FactType.RELATION, 2, 3,
             related=["F04"])
    add_fact("F10", "用户测试招募需要 20 名参与者", FactType.NUMBER, 2, 2)
    add_fact("F11", "王芳是设计团队的负责人，周四到岗", FactType.NAME, 2, 4)

    # Day 3 facts (mid-week, facts start to accumulate)
    add_fact("F12", "客户 demo 推迟到下周三（9 月 10 日）", FactType.DATE, 3, 1,
             related=["F02"])
    add_fact("F13", "需要预留 5 万元应急预算用于安全审计", FactType.NUMBER, 3, 2)
    add_fact("F14", "不要用阿里云，用 AWS 北京区域", FactType.PREFERENCE, 3, 3)

    # Day 4 facts
    add_fact("F15", "王芳确认 UI 设计稿周五下班前交付", FactType.COMMITMENT, 4, 1,
             related=["F11"])
    add_fact("F16", "用户测试的可接受误差范围为 ±3%", FactType.NUMBER, 4, 2)
    add_fact("F17", "如果竞品分析没有完成，优先延期而不是砍质量", FactType.PREFERENCE, 4, 3,
             related=["F04", "F09"])

    # Day 5 facts (last day, tests immediate recall)
    add_fact("F18", "张伟建议把发布会提前到 9 月 10 日以避开国庆档期", FactType.DATE, 5, 1,
             related=["F02", "F12"])
    add_fact("F19", "最终预算调整为 135 万（含 5 万应急 + 10 万 buffer）", FactType.NUMBER, 5, 2,
             related=["F03", "F13"])
    add_fact("F20", "下周一全员 review，张伟主讲架构，李婷讲需求", FactType.COMMITMENT, 5, 3,
             related=["F01", "F07"])
    add_fact("F21", "陈工是外部安全顾问，下周二加入项目", FactType.NAME, 5, 4)
    add_fact("F22", "邮件确认：AWS 预算已批，发布会日期待定", FactType.COMMITMENT, 5, 5,
             related=["F14", "F18"])

    # ── Conversation turns ────────────────────────────────────────────────
    turns: list[ConversationTurn] = []

    def turn(day: int, idx: int, speaker: str, text: str, *fact_ids: str):
        t = ConversationTurn(
            day=day, turn_index=idx, speaker=speaker, text=text,
            facts_injected=[f for f in facts if f.fact_id in fact_ids],
        )
        turns.append(t)
        return t

    # ── Day 1 (Monday): Kickoff meeting + lunch ──────────────────────────
    turn(1, 1, "user", "早上好，今天的 kickoff 开始。张伟你先说一下技术架构的进展？", "F01", "F06")
    turn(1, 2, "colleague_A", "架构评审下周可以完成。预算方面，我们目前申请了 120 万。", "F03")
    turn(1, 3, "user", "好的。另外，这周五之前我需要一份竞品分析报告。", "F04")
    turn(1, 4, "colleague_B", "用户调研显示绝大多数用户偏好深色模式的 UI。", "F05")
    turn(1, 5, "user", "对了，李婷是新来的产品经理，会负责后续的需求梳理。大家多关照。", "F07")
    turn(1, 6, "colleague_A", "下午我和张伟对一下接口方案，明天同步。")
    turn(1, 7, "user", "行。先去吃饭吧，下午继续。")

    # ── Day 2 (Tuesday): Planning details ─────────────────────────────────
    turn(2, 1, "colleague_A", "服务器采购我确认了，需要预留 2 周交付时间。", "F08")
    turn(2, 2, "user", "用户测试招募多少人了？目标是 20 名参与者。", "F10")
    turn(2, 3, "colleague_B", "竞品分析在做。主要对标：字节的飞书文档和 Notion AI。", "F09")
    turn(2, 4, "user", "设计团队的负责人王芳周四到岗，到时候和她对齐 UI。", "F11")
    turn(2, 5, "colleague_A", "收到。120 万预算我先按这个数做规划。")
    turn(2, 6, "colleague_B", "竞品 A 的协作体验确实好，B 的 AI 功能很强。各有优势。")

    # ── Day 3 (Wednesday): Mid-week adjustments ───────────────────────────
    turn(3, 1, "user", "客户那边说 demo 推迟到下周三，也就是 9 月 10 日。", "F12")
    turn(3, 2, "colleague_A", "另外我们需要预留 5 万元应急预算，用于安全审计。", "F13")
    turn(3, 3, "user", "云平台选型定了——不要用阿里云，用 AWS 北京区域。", "F14")
    turn(3, 4, "colleague_B", "竞品分析进度 70%，明天下班前能出初版。")
    turn(3, 5, "colleague_A", "AWS 北京的价格我明天拉个表出来。")

    # ── Day 4 (Thursday): Design alignment + quality decisions ────────────
    turn(4, 1, "user", "王芳来了，她说 UI 设计稿周五下班前交付。", "F15")
    turn(4, 2, "colleague_B", "用户测试的可接受误差范围定为 ±3%，大家注意。", "F16")
    turn(4, 3, "user", "优先级也很明确：如果竞品分析没完成，优先延期而不是砍质量。", "F17")
    turn(4, 4, "colleague_A", "明白。AWS 报价出来了，比预算略高一点。")
    turn(4, 5, "colleague_B", "竞品分析初版已经发群里了，大家看看。")

    # ── Day 5 (Friday): Final alignments ──────────────────────────────────
    turn(5, 1, "user", "张伟建议把发布会提前到 9 月 10 日以避开国庆档期。", "F18")
    turn(5, 2, "colleague_A", "最终预算调整为 135 万——含 5 万应急 + 10 万 buffer。", "F19")
    turn(5, 3, "user", "下周一全员 review：张伟主讲架构，李婷讲需求。", "F20")
    turn(5, 4, "colleague_B", "外部安全顾问陈工下周二加入项目。", "F21")
    turn(5, 5, "user", "我刚发了邮件确认：AWS 预算已批，发布会日期待定。", "F22")
    turn(5, 6, "colleague_A", "王芳的设计稿已经交上来了，质量不错。")

    # ── Queries (test questions for the memory system) ────────────────────
    queries = [
        # Easy — same-day recall (day 1)
        Query("Q01", "今天 kickoff 上谁负责技术架构？", ["F01"], day_asked=1, difficulty="easy"),
        Query("Q02", "后端和前端分别用什么技术栈？", ["F06"], day_asked=1, difficulty="easy"),

        # Medium — 1-day recall (day 2, asking about day 1)
        Query("Q03", "昨天提到的预算金额是多少？", ["F03"], day_asked=2, difficulty="medium"),

        # Medium — 1-2 day recall
        Query("Q04", "竞品分析对标的是哪两个产品？", ["F09"], day_asked=3, difficulty="medium"),

        # Medium — commitments
        Query("Q05", "竞品分析报告的截止日期是什么时候？", ["F04"], day_asked=3, difficulty="medium"),
        Query("Q06", "谁是新来的产品经理？她负责什么？", ["F07"], day_asked=3, difficulty="medium"),

        # Medium — preferences
        Query("Q07", "云平台选型定了哪家？为什么不用阿里云？", ["F14"], day_asked=4, difficulty="medium"),

        # Hard — 4-day recall
        Query("Q08", "周一的 kickoff 上，用户对 UI 有什么偏好？", ["F05"], day_asked=5, difficulty="hard"),

        # Hard — multi-day evolving fact
        Query("Q09", "最初的预算和最终预算各是多少？分别包含什么？", ["F03", "F13", "F19"],
              day_asked=5, difficulty="hard", requires_multi_hop=True),

        # Hard — multi-hop relation
        Query("Q10", "竞品分析如果没完成应该怎么处理？依据是什么？", ["F17", "F04", "F09"],
              day_asked=5, difficulty="hard", requires_multi_hop=True),

        # Hard — temporal conflict resolution
        Query("Q11", "发布会的日期变了几次？现在定的是哪天？", ["F02", "F12", "F18", "F22"],
              day_asked=5, difficulty="hard", requires_multi_hop=True),

        # Hard — cross-day people
        Query("Q12", "王芳是谁？她承诺了什么事情？", ["F11", "F15"],
              day_asked=5, difficulty="hard", requires_multi_hop=True),

        # Hard — number precision
        Query("Q13", "用户测试需要多少人？误差范围是多少？", ["F10", "F16"],
              day_asked=5, difficulty="hard", requires_multi_hop=True),

        # Hard — external person
        Query("Q14", "下周有哪些外部人员会参与项目？他们的角色是什么？", ["F21"],
              day_asked=5, difficulty="hard"),

        # Medium — self-consistency
        Query("Q15", "下周一的全员 review 由谁主讲？讲什么内容？", ["F20"],
              day_asked=5, difficulty="medium"),
    ]

    return Scenario(
        name="workday-5d",
        description=(
            "5-day workplace simulation with 20+ injected facts across "
            "team meetings, 1:1 chats, and decision threads. Tests recall "
            "at distances from same-day to 5 days, including multi-hop "
            "reasoning and temporal conflict resolution."
        ),
        num_days=5,
        turns=turns,
        facts=facts,
        queries=queries,
    )
