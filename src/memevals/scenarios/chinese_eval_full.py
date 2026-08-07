"""
Full Chinese evaluation set — 5 days, 4 speakers, 50+ queries.

Three subsets per Kimi report MVP spec:
  S1 — 流式摄入 (streaming recall): temporal distance, same-day → 5-day
  S2 — 说话人归因 (speaker attribution): who said what, speaker-filtered
  S3 — 可变状态 (fact evolution): budget/deadline/personnel changes

Design: facts evolve across days with deliberate contradictions between
speakers. Queries require distinguishing WHO from WHAT from WHEN —
exactly the capability no existing system provides.
"""

from memevals.scenarios.base import Scenario, ConversationTurn, Fact, Query, FactType


def build_full_chinese_eval() -> Scenario:
    facts: list[Fact] = []
    def f(fid, content, ftype, day, turn, related=None):
        fact = Fact(fact_id=fid, content=content, fact_type=ftype,
                    day_injected=day, turn_injected=turn,
                    related_fact_ids=related or [])
        facts.append(fact)

    # ── Facts (30 facts, many evolving) ─────────────────────────────
    # Day 1 — project kickoff
    f("F01", "张总说Q3预算是120万", FactType.NUMBER, 1, 1)
    f("F02", "李总定发布日期9月15日", FactType.DATE, 1, 2)
    f("F03", "王工推荐用阿里云做基础设施", FactType.PREFERENCE, 1, 3)
    f("F04", "用户说需要竞品分析本周五完成", FactType.COMMITMENT, 1, 4)
    f("F05", "张总提了服务器要32核64G", FactType.NUMBER, 1, 1)
    f("F06", "李总说设计团队周三到岗", FactType.NAME, 1, 5)

    # Day 2 — adjustments begin
    f("F07", "张总把预算改成了135万", FactType.NUMBER, 2, 1, ["F01"])
    f("F08", "李总说发布提前到9月10日", FactType.DATE, 2, 2, ["F02"])
    f("F09", "用户反对用阿里云建议换AWS", FactType.PREFERENCE, 2, 3, ["F03"])
    f("F10", "王工说竞品分析完成了70%", FactType.COMMITMENT, 2, 4, ["F04"])
    f("F11", "李总确认设计团队是王芳带队", FactType.NAME, 2, 5, ["F06"])

    # Day 3 — conflicts emerge
    f("F12", "李总说预算还要加应急储备150万", FactType.NUMBER, 3, 1, ["F01","F07"])
    f("F13", "张总说测试时间不够推迟到9月20日", FactType.DATE, 3, 2, ["F02","F08"])
    f("F14", "李总拍板用AWS北京区域", FactType.PREFERENCE, 3, 3, ["F03","F09"])
    f("F15", "张总说竞品分析可以延到下周一", FactType.COMMITMENT, 3, 4, ["F04","F10"])
    f("F16", "王工请假陈工明天接手代码", FactType.NAME, 3, 5)

    # Day 4 — resolution and new problems
    f("F17", "张总最终确定预算160万含安全审计", FactType.NUMBER, 4, 1, ["F01","F07","F12"])
    f("F18", "李总说发布就定9月20日不变了", FactType.DATE, 4, 2, ["F02","F08","F13"])
    f("F19", "用户确认AWS北京区域合规没问题", FactType.PREFERENCE, 4, 3, ["F03","F09","F14"])
    f("F20", "陈工说王工的代码已经跑通CI", FactType.COMMITMENT, 4, 4, ["F16"])
    f("F21", "李总要求加安全审计预算5万", FactType.NUMBER, 4, 5, ["F17"])
    f("F22", "用户建议前端用React不用Vue", FactType.PREFERENCE, 4, 6)

    # Day 5 — final wrap
    f("F23", "张总说服务器配置降为16核32G省钱", FactType.NUMBER, 5, 1, ["F05"])
    f("F24", "李总最终确认发布9月20日下午3点", FactType.DATE, 5, 2, ["F02","F08","F13","F18"])
    f("F25", "陈工正式接手项目后端开发", FactType.NAME, 5, 3, ["F16","F20"])
    f("F26", "张总说预算追回10万buffer总共150万", FactType.NUMBER, 5, 4, ["F01","F07","F12","F17","F21"])
    f("F27", "李总拍板React方案前端下周启动", FactType.PREFERENCE, 5, 5, ["F22"])
    f("F28", "用户说竞品分析最终版已发邮件", FactType.COMMITMENT, 5, 6, ["F04","F10","F15"])
    f("F29", "王工远程参会说下周一回归", FactType.NAME, 5, 7, ["F16"])
    f("F30", "李总最后总结项目总预算150万含全部", FactType.NUMBER, 5, 8, ["F01","F07","F12","F17","F21","F26"])

    # ── Conversation turns (42 turns across 5 days) ──────────────────
    turns: list[ConversationTurn] = []
    def t(day, idx, speaker, text, *fact_ids):
        turn = ConversationTurn(day=day, turn_index=idx, speaker=speaker, text=text,
                                facts_injected=[f for f in facts if f.fact_id in fact_ids])
        turns.append(turn)

    # Day 1 — Kickoff (6 turns)
    t(1, 1, "张总", "咱们Q3产品启动。张总说Q3预算是120万，服务器要32核64G。", "F01","F05")
    t(1, 2, "李总", "时间节点上李总定发布日期9月15日，大家记住。", "F02")
    t(1, 3, "王工", "技术选型上王工推荐用阿里云做基础设施，他们有新出的容器服务。", "F03")
    t(1, 4, "用户", "市场这边用户说需要竞品分析本周五完成，王工你辛苦一下。", "F04")
    t(1, 5, "李总", "另外李总说设计团队周三到岗，UI方案要同步启动。", "F06")
    t(1, 6, "张总", "好，明天继续过技术方案，大家带着想法来。")

    # Day 2 — Shifts (6 turns)
    t(2, 1, "张总", "昨晚重算了一下，120万不够。张总把预算改成了135万。", "F07")
    t(2, 2, "李总", "客户那边催得紧，李总说发布提前到9月10日。", "F08")
    t(2, 3, "用户", "阿里云最近出过事故，用户反对用阿里云建议换AWS，海外稳定性好很多。", "F09")
    t(2, 4, "王工", "王工说竞品分析完成了70%，明天下班前出初版。", "F10")
    t(2, 5, "李总", "设计那边李总确认设计团队是王芳带队，周四来。", "F11")
    t(2, 6, "张总", "AWS的话要确认合规，明天找法务。")

    # Day 3 — Conflict (6 turns)
    t(3, 1, "李总", "综合评估后李总说预算还要加应急储备150万，安全不能省。", "F12")
    t(3, 2, "张总", "测试压力大，张总说测试时间不够推迟到9月20日。", "F13")
    t(3, 3, "李总", "云的事不纠结了李总拍板用AWS北京区域，合规OK。", "F14")
    t(3, 4, "张总", "竞品分析张总说竞品分析可以延到下周一，质量优先。", "F15")
    t(3, 5, "王工", "不好意思王工请假陈工明天接手代码，陈工很强的。", "F16")
    t(3, 6, "李总", "行，陈工我认识，架构经验丰富。")

    # Day 4 — Resolution (7 turns)
    t(4, 1, "张总", "数字算完了。张总最终确定预算160万含安全审计。", "F17")
    t(4, 2, "李总", "李总说发布就定9月20日不变了，别改了。", "F18")
    t(4, 3, "用户", "用户确认AWS北京区域合规没问题，法务过了。", "F19")
    t(4, 4, "陈工", "陈工说王工的代码已经跑通CI，架构我看了一遍挺好的。", "F20")
    t(4, 5, "李总", "安全审计李总要求加安全审计预算5万，这个必须花。", "F21")
    t(4, 6, "用户", "前端选型用户建议前端用React不用Vue，生态好招人。", "F22")
    t(4, 7, "张总", "React没问题，下周开始搭框架。")

    # Day 5 — Final (9 turns)
    t(5, 1, "张总", "成本要控一下。张总说服务器配置降为16核32G省钱，够用了。", "F23")
    t(5, 2, "李总", "李总最终确认发布9月20日下午3点，都记下来。", "F24")
    t(5, 3, "陈工", "陈工正式接手项目后端开发，我已经熟悉全部代码。", "F25")
    t(5, 4, "张总", "预算调整张总说预算追回10万buffer总共150万，把安全5万含进去。", "F26")
    t(5, 5, "李总", "李总拍板React方案前端下周启动，不用Vue了。", "F27")
    t(5, 6, "用户", "用户说竞品分析最终版已发邮件，大家都收到。", "F28")
    t(5, 7, "王工", "王工远程参会说下周一回归，谢谢陈工救火。", "F29")
    t(5, 8, "李总", "李总最后总结项目总预算150万含全部，就这样定了。", "F30")
    t(5, 9, "张总", "好，下周全员review。散会。")

    # ── Queries (50+ across 3 subsets) ───────────────────────────────
    queries = []

    # === S1: 流式摄入 — temporal distance recall (15 queries) ===
    # Same-day recall (day 1)
    queries.extend([
        Query("S1-01", "第一天张总说的预算是多少？", ["F01"], day_asked=1, difficulty="easy"),
        Query("S1-02", "第一天李总定的发布日期是什么？", ["F02"], day_asked=1, difficulty="easy"),
        Query("S1-03", "王工第一天推荐了什么技术方案？", ["F03"], day_asked=1, difficulty="easy"),
        Query("S1-04", "第一天谁提了服务器配置的要求？什么配置？", ["F05"], day_asked=1, difficulty="easy"),
    ])

    # 1-day recall
    queries.extend([
        Query("S1-05", "昨天王工的竞品分析进度是多少？", ["F10"], day_asked=3, difficulty="medium"),
        Query("S1-06", "昨天谁主张换掉阿里云？理由是什么？", ["F09"], day_asked=3, difficulty="medium"),
    ])

    # 2-day recall
    queries.extend([
        Query("S1-07", "两天前李总定的发布日期是几号？", ["F02"], day_asked=3, difficulty="medium"),
        Query("S1-08", "两天前张总说的服务器配置是什么？", ["F05"], day_asked=3, difficulty="medium"),
    ])

    # 3-4 day recall (hard)
    queries.extend([
        Query("S1-09", "第一天开会时谁提了要用阿里云？", ["F03"], day_asked=5, difficulty="hard"),
        Query("S1-10", "项目启动时竞品分析的截止日期是什么？谁提的？", ["F04"], day_asked=5, difficulty="hard"),
        Query("S1-11", "第一天张总除了预算还提到了什么技术细节？", ["F05"], day_asked=5, difficulty="hard"),
        Query("S1-12", "最开始设计团队是谁带队？", ["F06"], day_asked=5, difficulty="hard"),
    ])

    # Stream continuity — same query asked on different days
    queries.extend([
        Query("S1-13", "今天的发布日期定了吗？", ["F02"], day_asked=1, difficulty="easy"),
        Query("S1-14", "现在的发布日期是什么时候？", ["F08","F02"], day_asked=3, difficulty="medium"),
        Query("S1-15", "最终发布日期是哪天？", ["F18","F24"], day_asked=5, difficulty="hard"),
    ])

    # === S2: 说话人归因 — speaker-filtered recall (18 queries) ===
    # Single-speaker attribution
    queries.extend([
        Query("S2-01", "张总在整个项目期间一共提了几次预算？", ["F01","F07","F17","F23","F26"],
              day_asked=5, difficulty="hard", requires_multi_hop=True),
        Query("S2-02", "只看李总说的话，发布日期一共变了几次？", ["F02","F08","F18","F24"],
              day_asked=5, difficulty="hard", requires_multi_hop=True),
        Query("S2-03", "王工在项目中的角色变化是什么？", ["F03","F10","F16","F29"],
              day_asked=5, difficulty="hard", requires_multi_hop=True),
        Query("S2-04", "用户在整个过程中提了哪些建议？", ["F04","F09","F19","F22","F28"],
              day_asked=5, difficulty="hard", requires_multi_hop=True),
    ])

    # Cross-speaker comparison
    queries.extend([
        Query("S2-05", "关于云平台，王工和用户各是什么意见？", ["F03","F09"],
              day_asked=5, difficulty="hard"),
        Query("S2-06", "张总和李总对预算的数字有过分歧吗？分别是什么？",
              ["F01","F07","F12","F17","F21","F26","F30"],
              day_asked=5, difficulty="hard", requires_multi_hop=True),
        Query("S2-07", "谁推动了发布日期从9月15日到9月20日的全部变化？",
              ["F02","F08","F13","F18","F24"],
              day_asked=5, difficulty="hard", requires_multi_hop=True),
        Query("S2-08", "关于竞品分析这件事，用户和张总的意见有什么不同？",
              ["F04","F15","F28"], day_asked=5, difficulty="hard"),
    ])

    # Speaker-specific recall (what did person X say about topic Y?)
    queries.extend([
        Query("S2-09", "张总对服务器配置是什么意见？后来改了吗？", ["F05","F23"],
              day_asked=5, difficulty="hard"),
        Query("S2-10", "李总在第四天做了什么决定？", ["F18","F21","F27"],
              day_asked=5, difficulty="hard", requires_multi_hop=True),
        Query("S2-11", "陈工是哪天开始参与项目的？他说了什么？", ["F20","F25"],
              day_asked=5, difficulty="hard"),
        Query("S2-12", "李总在最后一天总结时说的预算数字是什么？", ["F30"],
              day_asked=5, difficulty="medium"),
        Query("S2-13", "用户对前端技术选型的建议是什么？谁拍板的？", ["F22","F27"],
              day_asked=5, difficulty="hard"),
        Query("S2-14", "王工在请假之前做了什么？回来后说了什么？", ["F10","F16","F29"],
              day_asked=5, difficulty="hard", requires_multi_hop=True),
    ])

    # Negation / counterfactual
    queries.extend([
        Query("S2-15", "有没有人反对用阿里云？是谁？", ["F09"],
              day_asked=5, difficulty="medium"),
        Query("S2-16", "谁从来没有参与过预算的讨论？", [],
              day_asked=5, difficulty="hard"),
    ])

    # === S3: 可变状态 — fact evolution (20 queries) ===
    # Budget evolution (6 changes: 120→135→150→160→150→150)
    queries.extend([
        Query("S3-01", "预算一共变了几次？最初和最后各是多少？",
              ["F01","F07","F12","F17","F21","F26","F30"],
              day_asked=5, difficulty="hard", requires_multi_hop=True),
        Query("S3-02", "预算第一次变化是谁提出来的？从多少到多少？",
              ["F01","F07"], day_asked=5, difficulty="hard"),
        Query("S3-03", "项目过程中预算的最高值是多少？谁定的？",
              ["F17"], day_asked=5, difficulty="hard"),
        Query("S3-04", "预算有没有往下降过？从多少降到多少？",
              ["F17","F26","F30"], day_asked=5, difficulty="hard", requires_multi_hop=True),
        Query("S3-05", "最终预算和最初的120万差了多少？多出来的钱主要花在哪？",
              ["F01","F30","F21"], day_asked=5, difficulty="hard", requires_multi_hop=True),
    ])

    # Deadline evolution (4 changes: 9/15→9/10→9/20→9/20→9/20 15:00)
    queries.extend([
        Query("S3-06", "发布日期变了几次？最终定在什么时候？",
              ["F02","F08","F13","F18","F24"],
              day_asked=5, difficulty="hard", requires_multi_hop=True),
        Query("S3-07", "发布日期有没有被提前过？谁主张的？",
              ["F02","F08"], day_asked=5, difficulty="hard"),
        Query("S3-08", "发布日期被推迟的原因是什么？谁做的决定？",
              ["F13"], day_asked=5, difficulty="medium"),
        Query("S3-09", "从最初到最终发布日期一共推迟了几天？",
              ["F02","F24"], day_asked=5, difficulty="hard"),
    ])

    # Cloud vendor evolution (阿里云 → AWS)
    queries.extend([
        Query("S3-10", "云平台最开始选的是什么？最后选的是什么？",
              ["F03","F14"], day_asked=5, difficulty="hard"),
        Query("S3-11", "从阿里云换到AWS的过程中经历了哪些步骤？",
              ["F03","F09","F14","F19"],
              day_asked=5, difficulty="hard", requires_multi_hop=True),
        Query("S3-12", "最终云平台的选型是谁拍板的？在哪天？",
              ["F14"], day_asked=5, difficulty="medium"),
    ])

    # Personnel changes (王工→陈工→王工回归)
    queries.extend([
        Query("S3-13", "王工在项目中经历了什么变化？",
              ["F03","F10","F16","F29"],
              day_asked=5, difficulty="hard", requires_multi_hop=True),
        Query("S3-14", "陈工是什么时候加入项目的？为什么加入？",
              ["F16","F20"], day_asked=5, difficulty="hard"),
        Query("S3-15", "王工和陈工之间怎么交接的？",
              ["F16","F20","F25"], day_asked=5, difficulty="hard", requires_multi_hop=True),
    ])

    # Cross-topic evolution
    queries.extend([
        Query("S3-16", "服务器配置从最初到最后怎么变的？省了多少钱？",
              ["F05","F23"], day_asked=5, difficulty="hard"),
        Query("S3-17", "竞品分析的截止日期变了几次？原因分别是什么？",
              ["F04","F10","F15","F28"],
              day_asked=5, difficulty="hard", requires_multi_hop=True),
        Query("S3-18", "整个项目中哪些事情是由李总最终拍板的？",
              ["F14","F18","F21","F24","F27","F30"],
              day_asked=5, difficulty="hard", requires_multi_hop=True),
        Query("S3-19", "项目中出现了哪些不同意见？分别是怎么解决的？",
              ["F03","F09","F14","F04","F15","F22","F27"],
              day_asked=5, difficulty="hard", requires_multi_hop=True),
        Query("S3-20", "如果只看最后一天，项目当前的状态总结是什么？",
              ["F24","F25","F26","F27","F28","F29","F30"],
              day_asked=5, difficulty="hard", requires_multi_hop=True),
    ])

    return Scenario(
        name="chinese-eval-full",
        description=(
            "Full Chinese evaluation set: 5 days, 4 speakers, 42 turns,"
            "30 facts (12 with evolution chains), 50+ queries across"
            "3 subsets — streaming recall (S1, 15q), speaker attribution"
            "(S2, 16q), fact evolution (S3, 20q)."
        ),
        num_days=5,
        turns=turns,
        facts=facts,
        queries=queries,
    )
