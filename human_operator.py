"""Human operator: when the agent needs info that is not in FACTS, the
question is printed to the console and the operator's answer is returned.
For automated runs (tests / sim --persona all) scripted answers can be
supplied instead of typing."""
from __future__ import annotations


class Operator:
    def __init__(self, scripted_answers: list[str] | None = None, out=print,
                 input_fn=None):
        self._scripted = list(scripted_answers or [])
        self._out = out
        self._input_fn = input_fn  # e.g. ConsoleTransport.read_line (single stdin consumer)

    def ask(self, question: str) -> str:
        self._out("")
        self._out("=" * 60)
        self._out(f"[OPERATOR NEEDED] {question}")
        if self._scripted:
            answer = self._scripted.pop(0)
            self._out(f"[operator, scripted] {answer}")
        elif self._input_fn is not None:
            self._out("Type the answer for the guest, then press Enter:")
            answer = self._input_fn() or ""
            self._out(f"[operator] {answer}")
        else:
            self._out("Type the answer for the guest, then press Enter:")
            try:
                answer = input("[operator] ").strip()
            except EOFError:
                answer = ""
        self._out("=" * 60)
        return answer
