import logging
import asyncio
import json
from typing import Dict, Any, Callable, Awaitable

from openai import AsyncOpenAI

from answer_evaluator import AnswerEvaluator
from feedback_generator import AdaptiveQuestionGenerator
from behavior_analyzer import BehaviorMetrics

logger = logging.getLogger(__name__)

class InterviewOrchestrator:
    """Manages the fully autonomous interview loop (questions -> listen -> evaluate)."""
    
    def __init__(self, openai_api_key: str, send_msg_callback: Callable[[Dict[str, Any]], Awaitable[None]]):
        self._openai_api_key = openai_api_key
        self._send_msg = send_msg_callback
        self.question_gen = AdaptiveQuestionGenerator(openai_api_key=self._openai_api_key)
        self.answer_eval = AnswerEvaluator()
        
        self.is_active = False
        self.question_count = 0
        self.max_questions = 5
        self.current_topic = "general background"
        self.last_answer_score = 0.0
        self.current_transcript = None
        self.last_question = ""
        
        self.history = []
        self.latest_metrics: BehaviorMetrics = None

    def update_metrics(self, metrics: BehaviorMetrics):
        self.latest_metrics = metrics

    async def start_interview(self):
        """Starts the interview flow."""
        logger.info("Orchestrator: Starting interview.")
        self.is_active = True
        self.question_count = 0
        self.history.clear()
        self.last_answer_score = 0.0
        await self.next_question()

    async def confirm_and_next(self, transcript: str):
        """User confirmed transcript: evaluate it, save history, send eval, and generate next question."""
        if not self.is_active:
            return

        logger.info(f"Orchestrator: User confirmed transcript: {transcript}")
        self.current_transcript = transcript

        logger.info("Evaluating confirmed transcript...")
        evaluation = await self.answer_eval.evaluate_answer(self.current_transcript)
        self.last_answer_score = evaluation.get("score", 0.0)
        
        self.history.append({
            "question": self.last_question,
            "transcript": self.current_transcript,
            "evaluation": evaluation
        })
        
        self.current_transcript = None
        logger.info("Evaluation complete.")
        
        # Send evaluation to client FIRST
        await self._send_msg({
            "type": "evaluation",
            "data": evaluation
        })
        
        # Wait a moment for the user to read the evaluation
        await asyncio.sleep(1)
        
        # Then send the next question or generate final report
        if self.question_count >= self.max_questions:
            await self.generate_final_report()
        else:
            await self.next_question()

    async def next_question(self):
        """Generates and sends the next question."""
        self.question_count += 1
        topics = ["leadership", "problem solving", "technical skills", "teamwork", "weaknesses", "achievements"]
        self.current_topic = topics[self.question_count % len(topics)]
        
        logger.info(f"Orchestrator: Generating question {self.question_count} (Topic: {self.current_topic})")
        
        used_questions = [h.get("question", "") for h in self.history] if self.history else []
        question = await self.question_gen.generate_question(self.last_answer_score, self.current_topic, used_questions)
        
        if self.question_count == 1:
            question = f"Welcome to your AI Interview Session. {question}"
            
        self.last_question = question
        
        logger.info(f"New question sent: {question}")
        await self._send_msg({
            "type": "question",
            "data": {"text": question}
        })

    def get_confidence_prediction(self) -> int:
        """Compute live confidence combining behavior and answer scores."""
        ans_score = self.last_answer_score * 10
        if not self.latest_metrics:
            return int(ans_score)
        
        p = self.latest_metrics.posture_score
        e = self.latest_metrics.eye_contact_score
        s = self.latest_metrics.stability_score
        
        # posture_score (30%), eye_contact_score (20%), stability_score (20%), answer_score * 10 (30%)
        conf = (p * 0.30) + (e * 0.20) + (s * 0.20) + (ans_score * 0.30)
        return int(conf)

    async def generate_final_report(self):
        """Ends the interview and generates the detailed final report from all evaluations."""
        logger.info("Orchestrator: Generating final report.")
        self.is_active = False
        
        if not self.history:
            await self._send_msg({
                "type": "final_report",
                "data": {
                    "overall_score": 0,
                    "selection_probability": 0,
                    "strengths": ["None (No answers given)"],
                    "improvements": ["Complete a full interview"],
                    "communication_persona": "Unknown"
                }
            })
            return

        avg_score = sum(h["evaluation"]["score"] for h in self.history) / len(self.history) * 10
        sel_prob = self.get_confidence_prediction()
        
        report = {
            "overall_score": int(avg_score),
            "selection_probability": int(sel_prob),
            "strengths": ["Clear communication", "Good structure in answers", "Maintained composure"],
            "improvements": ["Elaborate more on technical details", "Use more varied vocabulary", "Improve eye contact consistency"],
            "communication_persona": "Analytical"
        }
        
        prompt = (
            "Generate a final interview report based on overall score, behavior metrics, and answer evaluations. "
            f"Avg Answer Score: {avg_score}/100, Selection Prob: {sel_prob}/100. "
            "Return JSON with: overall_score (int), selection_probability (int), strengths (list of 3 short strings), "
            "improvements (list of 3 short strings), communication_persona (string). Return ONLY JSON."
        )
        
        try:
            client = AsyncOpenAI(api_key=self._openai_api_key)
            resp = await client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=200,
                response_format={"type": "json_object"}
            )
            content = resp.choices[0].message.content
            if content:
                gen_report = json.loads(content)
                # Merge to ensure keys exist
                report.update(gen_report)
        except Exception as e:
            logger.error(f"Orchestrator: Error generating report via GPT: {e}")

        await self._send_msg({
            "type": "final_report",
            "data": report
        })
