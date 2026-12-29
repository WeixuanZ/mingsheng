from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StabilizerUpdate:
    committed: str
    tentative: str


class LocalAgreementStabilizer:
    """LocalAgreement-2 streaming caption stabilizer (Macháček et al., IJCNLP-AACL 2023).

    Guarantees monotonic committed text so finalized CJK clauses never flicker or re-layout
    while live tentative tokens stream on the trailing muted line.
    """

    def __init__(self, agreement_window: int = 2) -> None:
        self.agreement_window = max(2, agreement_window)
        self._committed: str = ""
        self._recent: list[str] = []

    def ingest(self, hypothesis: str) -> StabilizerUpdate:
        clean = hypothesis.strip()
        if not clean:
            return StabilizerUpdate(committed=self._committed, tentative="")

        self._recent.append(clean)
        if len(self._recent) > self.agreement_window:
            self._recent = self._recent[-self.agreement_window :]

        if len(self._recent) == self.agreement_window:
            lcp = self.longest_common_prefix(self._recent)
            if len(lcp) > len(self._committed) and lcp.startswith(self._committed):
                self._committed = lcp

        tentative = clean[len(self._committed) :] if clean.startswith(self._committed) else ""
        return StabilizerUpdate(committed=self._committed, tentative=tentative)

    def finalize(self, confirmed_text: str) -> StabilizerUpdate:
        clean = confirmed_text.strip()
        if clean:
            self._committed = clean
        self._recent.clear()
        return StabilizerUpdate(committed=self._committed, tentative="")

    def reset(self) -> None:
        self._committed = ""
        self._recent.clear()

    @staticmethod
    def longest_common_prefix(strings: list[str]) -> str:
        if not strings:
            return ""
        prefix = strings[0]
        for s in strings[1:]:
            limit = min(len(prefix), len(s))
            i = 0
            while i < limit and prefix[i] == s[i]:
                i += 1
            prefix = prefix[:i]
            if not prefix:
                break
        return prefix
