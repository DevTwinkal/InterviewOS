import os
import json
import logging
from typing import Dict, Any

from openai import AsyncOpenAI

logger = logging.getLogger(__name__)

class AnswerEvaluator:
    """Evaluates an interview answer using GPT-4o and returns structured JSON scores."""
    
    _SYSTEM_PROMPT = (
        "You are evaluating an interview answer. Score the following dimensions from 0 to 10: "
        "clarity, structure, depth, relevance. Also provide an overall 'score' from 0-10, "
        "and a 'summary_feedback' string of maximum 20 words. "
        "Return ONLY a valid JSON object matching this schema: "
        '{"score": float, "clarity": float, "structure": float, "depth": float, "relevance": float, "summary_feedback": "str"}'
    )

    def __init__(self) -> None:
        self._api_key = os.getenv("OPENAI_API_KEY")
        self._client = AsyncOpenAI(api_key=self._api_key) if self._api_key else None

    async def evaluate_answer(self, transcript: str) -> Dict[str, Any]:
        """Evaluate the transcript and return the JSON score dict."""
        if not self._client:
            logger.error("AnswerEvaluator: OPENAI_API_KEY is not set.")
            return self._fallback_evaluation()

        if not transcript or len(transcript.strip()) < 5:
            return self._fallback_evaluation(score=2.0, feedback="Answer was too short to evaluate properly.")

        user_msg = f"Evaluate this spoken interview answer:\n\"{transcript}\""
        
        try:
            response = await self._client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": self._SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                max_tokens=150,
                temperature=0.3,
                response_format={"type": "json_object"}
            )
            
            content = response.choices[0].message.content
            if content:
                eval_data = json.loads(content)
                logger.info(f"AnswerEvaluator: evaluation successful. {eval_data}")
                return eval_data
            
        except Exception as e:
            logger.error(f"AnswerEvaluator error during evaluation: {e}")
            
        return self._fallback_evaluation()

    def _fallback_evaluation(self, score: float = 6.0, feedback: str = "Good attempt, try to provide more specific examples.") -> Dict[str, Any]:
        """Provides a safe fallback evaluation if GPT fails."""
        return {
            "score": score,
            "clarity": score,
            "structure": score,
            "depth": score,
            "relevance": score,
            "summary_feedback": feedback
        }
