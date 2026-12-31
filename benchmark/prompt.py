"""Qwen text-only, non-thinking chat format for closed-set classification."""

from looper_sdk import Datum
from tokenizers import Tokenizer

from .data import Row, asset

MAX_LEN = 1024
MAX_REPLY = 32


class Prompt:
    """Use a common label vocabulary for the base model and both adapters."""

    def __init__(self, labels: list[str], *, no_labels: bool = False):
        self.tokenizer = Tokenizer.from_file(str(asset("tokenizer.json")))
        self.end = self.tokenizer.token_to_id("<|im_end|>")
        self.no_labels = no_labels
        instruction = "Classify the banking query. Reply with exactly one intent"
        if not no_labels:
            instruction += " from this list"
        instruction += ", preserving underscores. No explanation.\n"
        if not no_labels:
            instruction += "\n".join(labels)
        self.prefix = self.encode(
            f"<|im_start|>system\n{instruction}<|im_end|>\n<|im_start|>user\n"
        )
        self.suffix = self.encode(
            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        self.answers = {label: self.encode(label) + [self.end] for label in labels}
        if max(map(len, self.answers.values())) > MAX_REPLY:
            raise ValueError("Completion limit is too small for the label vocabulary")

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def query(self, text: str) -> list[int]:
        ids = self.prefix + self.encode(text) + self.suffix
        if len(ids) + MAX_REPLY > MAX_LEN:
            raise ValueError("Query exceeds the context budget")
        return ids

    def example(self, row: Row) -> Datum:
        """Supervise only the answer and its stop token."""
        prompt = self.query(row.text)
        answer = self.answers[row.label]
        return Datum(
            tokens=prompt + answer, weights=[0] * len(prompt) + [1] * len(answer)
        )

    def decode(self, ids) -> str:
        tokens = list(ids)
        if tokens and tokens[-1] == self.end:
            tokens.pop()
        return self.tokenizer.decode(tokens, skip_special_tokens=False).strip()
