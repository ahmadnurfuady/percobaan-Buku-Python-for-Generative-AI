import os, time
from dataclasses import dataclass, field
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

if os.environ.get("SUMOPOD_API_KEY"):
    api_key = os.environ["SUMOPOD_API_KEY"]
    base_url = os.environ.get("SUMOPOD_BASE_URL", "https://ai.sumopod.com/v1")
    default_llm_model = os.environ.get("SUMOPOD_LLM_MODEL", "deepseek-v4-flash")
elif os.environ.get("OPENROUTER_API_KEY"):
    api_key = os.environ["OPENROUTER_API_KEY"]
    base_url = "https://openrouter.ai/api/v1"
    default_llm_model = "openai/gpt-4o-mini"
else:
    api_key = os.environ.get("OPENAI_API_KEY")
    base_url = None
    default_llm_model = "gpt-4o-mini"

client = OpenAI(api_key=api_key, base_url=base_url)

@dataclass
class Message:
    role: str
    content: str
    timestamp: float = field(default_factory=time.time)

class SummaryMemory:
    """
    Maintains a sliding window of recent messages plus a compressed
    summary of older context. When the window overflows, the oldest
    turns are summarised and appended to the running summary.
    """
    def __init__(self, max_recent_turns: int = 6, summary_model: str = default_llm_model):
        self.max_recent = max_recent_turns
        self.summary_model = summary_model
        self._recent: list[Message] = []
        self._summary: str = ""

    def add(self, role: str, content: str) -> None:
        self._recent.append(Message(role=role, content=content))
        if len(self._recent) > self.max_recent * 2:
            # Compress the oldest half
            to_compress = self._recent[:self.max_recent]
            self._recent = self._recent[self.max_recent:]
            self._summary = self._compress(to_compress)

    def _compress(self, messages: list[Message]) -> str:
        """Summarise a list of messages into a single paragraph."""
        formatted = "\n".join(
            f"{m.role.upper()}: {m.content}" for m in messages
        )
        new_summary_prompt = f"""Summarise this conversation segment concisely (2-3 sentences).
Preserve key facts, decisions, and user preferences. Omit pleasantries.

{f"Previous summary: {self._summary}" if self._summary else ""}

Conversation segment:
{formatted}"""
        response = client.chat.completions.create(
            model=self.summary_model,
            max_tokens=256,
            messages=[{"role": "user", "content": new_summary_prompt}],
        )
        return response.choices[0].message.content.strip()

    def get_messages(self, system_prompt: str = "") -> list[dict]:
        """Build API message list with summary prepended to system."""
        result = []
        effective_system = system_prompt
        if self._summary:
            effective_system += f"\n\nConversation summary so far:\n{self._summary}"
        if effective_system:
            result.append({"role": "system", "content": effective_system.strip()})
        result.extend(
            {"role": m.role, "content": m.content} for m in self._recent
        )
        return result

    def stats(self) -> dict:
        return {
            "recent_messages": len(self._recent),
            "summary_chars": len(self._summary),
            "has_summary": bool(self._summary),
        }

if __name__ == "__main__":
    sm = SummaryMemory(max_recent_turns=1)
    sm.add("user", "Hi, my name is Budi and I live in Surabaya.")
    sm.add("assistant", "Hello Budi! Nice to meet you.")
    sm.add("user", "I am building an AI avatar project.")
    print("Stats:", sm.stats())
    print("Formatted messages:", sm.get_messages("You are helpful."))
