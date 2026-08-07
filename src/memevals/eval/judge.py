"""
Fact-level judges for evaluating memory recall quality.

Two implementations:
- KeywordJudge: fast, no API cost, good baseline. Checks for keyword overlap
  between fact content and agent answer.
- LLMJudge: uses an LLM to assess whether the answer contains the fact.
  More accurate but requires API calls.
"""

import re
from typing import Optional

from memevals.scenarios.base import Fact, Query
from memevals.eval.metrics import FactJudgment, FactJudgments


class KeywordJudge:
    """Judge fact recall by keyword overlap.

    Heuristic-based, zero cost, fast. Good for quick iteration.
    Limitation: can't assess semantic equivalence (e.g., "9月15日" vs "9月中旬").
    """

    def __init__(self, partial_threshold: float = 0.3, full_threshold: float = 0.6):
        self.partial_threshold = partial_threshold
        self.full_threshold = full_threshold

    def judge(
        self, query: Query, expected_facts: list[Fact], answer: str
    ) -> FactJudgments:
        judgments = []
        answer_lower = answer.lower()

        for fact in expected_facts:
            # Extract meaningful tokens from the fact (Chinese + English)
            fact_tokens = self._tokenize(fact.content)
            if not fact_tokens:
                judgments.append(FactJudgment(
                    fact_id=fact.fact_id, fact_content=fact.content,
                    recalled=False, partially_recalled=False, confidence=1.0,
                    reasoning="No tokens to match",
                ))
                continue

            # Count how many fact tokens appear in the answer
            matched = sum(1 for t in fact_tokens if t.lower() in answer_lower)
            ratio = matched / len(fact_tokens)

            recalled = ratio >= self.full_threshold
            partially_recalled = not recalled and ratio >= self.partial_threshold
            confidence = ratio

            reasoning = (
                f"Matched {matched}/{len(fact_tokens)} tokens "
                f"(ratio={ratio:.2f})"
            )
            judgments.append(FactJudgment(
                fact_id=fact.fact_id,
                fact_content=fact.content,
                recalled=recalled,
                partially_recalled=partially_recalled,
                confidence=confidence,
                reasoning=reasoning,
            ))

        return FactJudgments(judgments=judgments)

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """Extract meaningful tokens: Chinese characters, English words, numbers."""
        tokens = []
        # Chinese characters (bigrams for context)
        chinese_chars = re.findall(r'[一-鿿]+', text)
        for chunk in chinese_chars:
            tokens.append(chunk)
        # English words
        tokens.extend(re.findall(r'[a-zA-Z]+', text))
        # Numbers
        tokens.extend(re.findall(r'\d+', text))
        return tokens


class LLMJudge:
    """Judge fact recall using an LLM.

    More accurate than keyword matching — can detect semantic equivalence
    and partial recall with reasoning.
    """

    SYSTEM_PROMPT = """You are a precise fact-checking judge for an AI memory system.

Given:
1. A query asked by the user
2. A list of expected facts (ground truth from the conversation)
3. The AI memory system's answer

For each expected fact, judge whether it is:
- "recalled": the fact is present and correct in the answer
- "partially": the gist is correct but details are wrong/missing
- "not_recalled": the fact is absent or wrong

Output JSON only:
{
  "judgments": [
    {
      "fact_id": "<id>",
      "verdict": "recalled" | "partially" | "not_recalled",
      "confidence": 0.0-1.0,
      "reasoning": "<one sentence>"
    }
  ]
}"""

    def __init__(self, client=None, model: str = "gpt-4o-mini"):
        self.client = client
        self.model = model

    def judge(
        self, query: Query, expected_facts: list[Fact], answer: str
    ) -> FactJudgments:
        if not expected_facts:
            return FactJudgments(judgments=[])

        if self.client is None:
            # Fall back to keyword judge if no LLM client
            return KeywordJudge().judge(query, expected_facts, answer)

        import json

        facts_text = "\n".join(
            f"- {f.fact_id}: {f.content}" for f in expected_facts
        )

        user_prompt = f"""Query: {query.query_text}

Expected Facts:
{facts_text}

AI Memory Answer:
{answer}

Judge each expected fact."""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                response_format={"type": "json_object"},
                temperature=0.0,
            )
            raw = response.choices[0].message.content
            data = json.loads(raw)
        except Exception:
            # Fallback on any LLM error
            return KeywordJudge().judge(query, expected_facts, answer)

        judgments = []
        for j in data.get("judgments", []):
            verdict = j.get("verdict", "not_recalled")
            judgments.append(FactJudgment(
                fact_id=j.get("fact_id", "?"),
                fact_content="",
                recalled=(verdict == "recalled"),
                partially_recalled=(verdict == "partially"),
                confidence=float(j.get("confidence", 0.5)),
                reasoning=j.get("reasoning", ""),
            ))

        return FactJudgments(judgments=judgments)
