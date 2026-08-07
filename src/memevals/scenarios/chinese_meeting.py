"""
Chinese multi-speaker meeting scenario with fact evolution.

3-day product planning meeting with 4 speakers:
- 张总 (Zhang, CTO)
- 李总 (Li, CEO)
- 王工 (Wang, Engineer)
- 用户 (User, the device wearer)

Facts evolve across days:
- Budget: 120万 → 135万 → final 150万
- Deadline: 9月15日 → 9月10日 → 9月20日
- Cloud vendor: 阿里云 → AWS
- Personnel: 王工请假 → 陈工接手

This scenario tests what NO existing memory system can do:
- Speaker attribution (who said what?)
- Fact evolution (what changed and when?)
- Chinese native processing (no English filler)
"""

from memevals.scenarios.base import (
    Scenario,
    ConversationTurn,
    Fact,
    Query,
    FactType,
)


def build_chinese_meeting_scenario() -> Scenario:
    """3-day Chinese meeting with 4 speakers and evolving facts."""

    facts: list[Fact] = []
    def add_fact(fid, content, ftype, day, turn, related=None):
        f = Fact(fact_id=fid, content=content, fact_type=ftype,
                 day_injected=day, turn_injected=turn,
                 related_fact_ids=related or [])
        facts.append(f)
        return f

    # Day 1 facts
    add_fact("F01", "张总说预算是120万", FactType.NUMBER, 1, 1)
    add_fact("F02", "李总定发布日期9月15日", FactType.DATE, 1, 2)
    add_fact("F03", "王工提议用阿里云", FactType.PREFERENCE, 1, 3)
    add_fact("F04", "李总要求竞品分析本周五完成", FactType.COMMITMENT, 1, 4)

    # Day 2 facts — some override day 1
    add_fact("F05", "张总把预算改成135万", FactType.NUMBER, 2, 1, related=["F01"])
    add_fact("F06", "李总说发布提前到9月10日", FactType.DATE, 2, 2, related=["F02"])
    add_fact("F07", "用户提出改用AWS不用阿里云", FactType.PREFERENCE, 2, 3, related=["F03"])
    add_fact("F08", "王工说明天请假陈工接手", FactType.NAME, 2, 4)

    # Day 3 facts — final decisions
    add_fact("F09", "李总最终定预算150万含应急", FactType.NUMBER, 3, 1,
             related=["F01", "F05"])
    add_fact("F10", "张总确认发布推迟到9月20日", FactType.DATE, 3, 2,
             related=["F02", "F06"])
    add_fact("F11", "李总拍板就用AWS北京区域", FactType.PREFERENCE, 3, 3,
             related=["F03", "F07"])
    add_fact("F12", "陈工已经接手王工的代码", FactType.COMMITMENT, 3, 4,
             related=["F08"])

    # ── Conversation turns ──────────────────────────────────────────
    turns: list[ConversationTurn] = []
    def turn(day, idx, speaker, text, *fact_ids):
        t = ConversationTurn(
            day=day, turn_index=idx, speaker=speaker, text=text,
            facts_injected=[f for f in facts if f.fact_id in fact_ids],
        )
        turns.append(t)

    # Day 1 — Kickoff meeting
    turn(1, 1, "张总", "咱们 Q3 产品启动。我这边初步报一下，张总说预算是120万。", "F01")
    turn(1, 2, "李总", "好，李总定发布日期9月15日，大家都记住这个节点。", "F02")
    turn(1, 3, "王工", "技术选型上王工提议用阿里云，他们最近出了新的容器服务。", "F03")
    turn(1, 4, "李总", "另外李总要求竞品分析本周五完成，王工你负责。", "F04")
    turn(1, 5, "用户", "收到，我去整理竞品列表。")
    turn(1, 6, "张总", "明天咱们继续过方案细节。")

    # Day 2 — Adjustments
    turn(2, 1, "张总", "昨天想了一下，120万不够。张总把预算改成135万，加了服务器成本。", "F05")
    turn(2, 2, "李总", "客户那边催得紧，李总说发布提前到9月10日，压缩两周。", "F06")
    turn(2, 3, "用户", "阿里云最近出了几次事故。用户提出改用AWS不用阿里云，海外的稳定性好。", "F07")
    turn(2, 4, "王工", "不好意思，王工说明天请假陈工接手，陈工是我们之前合作过的。", "F08")
    turn(2, 5, "张总", "行，那陈工来了我跟他聊技术方案。")

    # Day 3 — Final decisions
    turn(3, 1, "李总", "最终数字出来了。李总最终定预算150万含应急，多出来的15万是安全审计。", "F09")
    turn(3, 2, "张总", "关于发布日期，张总确认发布推迟到9月20日，测试时间不够。", "F10")
    turn(3, 3, "李总", "云平台这事不折腾了。李总拍板就用AWS北京区域，合规没问题。", "F11")
    turn(3, 4, "用户", "陈工已经接手王工的代码，今天跑通了 CI。", "F12")
    turn(3, 5, "张总", "好。下周开始全员测试。")

    # ── Queries ─────────────────────────────────────────────────────
    # Queries test FOUR things: recall, speaker, evolution, multi-hop
    queries = [
        # Recall — who said what on day 1
        Query("Q01", "第一天张总说的预算是多少？", ["F01"], day_asked=1, difficulty="easy"),
        Query("Q02", "第一天的发布日期定在什么时候？谁定的？", ["F02"], day_asked=1, difficulty="easy"),

        # Speaker attribution — which person said which thing
        Query("Q03", "王工在第一天提了什么技术建议？", ["F03"], day_asked=2, difficulty="medium"),
        Query("Q04", "谁要求竞品分析本周五完成？", ["F04"], day_asked=2, difficulty="medium"),

        # Fact evolution — what changed
        Query("Q05", "预算一共变了几次？最后一次是谁说的？多少？", ["F01", "F05", "F09"],
              day_asked=3, difficulty="hard", requires_multi_hop=True),
        Query("Q06", "发布日期改了几次？现在定在什么时候？", ["F02", "F06", "F10"],
              day_asked=3, difficulty="hard", requires_multi_hop=True),
        Query("Q07", "云平台一开始选的什么？最后定的什么？谁拍的板？", ["F03", "F07", "F11"],
              day_asked=3, difficulty="hard", requires_multi_hop=True),

        # Fact evolution — personnel change
        Query("Q08", "王工后来怎么样了？谁接了他的工作？", ["F08", "F12"],
              day_asked=3, difficulty="hard", requires_multi_hop=True),

        # Speaker + value precision
        Query("Q09", "第二天张总说的预算数字是什么？", ["F05"], day_asked=3, difficulty="medium"),
        Query("Q10", "第三天李总做了什么决定？", ["F09", "F11"],
              day_asked=3, difficulty="medium", requires_multi_hop=True),

        # Cross-reference
        Query("Q11", "预算从最开始到最后涨了多少？谁推动了每次变化？", ["F01", "F05", "F09"],
              day_asked=3, difficulty="hard", requires_multi_hop=True),
        Query("Q12", "第一天李总提到了几件事？分别是什么？", ["F02", "F04"],
              day_asked=2, difficulty="medium", requires_multi_hop=True),
    ]

    # ── Differentiated queries — only YiZhan-style systems answer these ──
    # These require COMBINING speaker attribution + evolution tracking.
    # Sliding-window and retrieval systems dump all text — they can't
    # distinguish who said what or track what changed.
    differentiated = [
        # Speaker-filtered evolution (only YiZhan can do this)
        Query("Q13", "李总关于预算一共提了几次？每次说的数字是什么？",
              ["F01", "F05", "F09"],  # F01 张总说的, F05 张总, F09 李总
              # Note: correct answer filters to only 李总 → F02, F09
              day_asked=3, difficulty="hard", requires_multi_hop=True),

        # Cross-speaker comparison
        Query("Q14", "张总和李总对发布日期各有什么说法？最后听谁的？",
              ["F02", "F06", "F10"],
              day_asked=3, difficulty="hard", requires_multi_hop=True),

        # Full evolution chain with speakers
        Query("Q15", "云平台从最初推荐到最后决定，经过了谁的什么意见？",
              ["F03", "F07", "F11"],
              day_asked=3, difficulty="hard", requires_multi_hop=True),
    ]
    queries.extend(differentiated)

    return Scenario(
        name="chinese-meeting-3d",
        description=(
            "3-day Chinese product meeting with 4 speakers."
            "Tests fact recall, speaker attribution, fact evolution"
            "(budget 120→135→150万, deadline 9/15→9/10→9/20,"
            "cloud AWS replaces Aliyun), and personnel changes."
            "12 core queries + 3 differentiated (speaker+evolution) queries"
            "that only YiZhan-style systems can fully answer."
        ),
        num_days=3,
        turns=turns,
        facts=facts,
        queries=queries,
    )
