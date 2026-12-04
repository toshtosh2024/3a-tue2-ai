"""HP benchmark sequences, in assignment order."""
from dataclasses import dataclass


def expand(source: str) -> str:
    """Expand a nonempty expression of H/P atoms and repeated groups."""
    stack = [[]]
    i = 0
    while i < len(source):
        token = source[i]
        i += 1
        if token == "(":
            stack.append([])
            continue
        if token == ")" and len(stack) > 1 and stack[-1]:
            atom = "".join(stack.pop())
        elif token in ("H", "P"):
            atom = token
        else:
            raise ValueError(f"unexpected token at {i - 1}: {token!r}")
        start = i
        while i < len(source) and source[i] in "0123456789":
            i += 1
        repeats = int(source[start:i]) if i > start else 1
        if repeats < 1:
            raise ValueError("repeat count must be positive")
        stack[-1].append(atom * repeats)
    if len(stack) != 1 or not stack[0]:
        raise ValueError("empty or unclosed expression")
    return "".join(stack.pop())


@dataclass(frozen=True)
class Problem:
    expression: str
    target: int | None

    @property
    def sequence(self):
        return expand(self.expression)


BENCHMARKS = {
    "easy12": Problem("HHPHPHPPHPHH", None),
    "easy20": Problem("HPHPPHHPHPPHPHHPPHPH", -11),
    "UM36": Problem("PPPHHPPHHPPPPPHHHHHHHPPHHPPPPHHPPHPP", None),
    "UM48": Problem("PPHPPHHPPHHPPPPPHHHHHHHHHHPPPPPPHHPPHHPPHPPHHHHH", None),
    "UM64": Problem("HHHHHHHHHHHHPHPHPPHHPPHHPPHPPHHPPHHPPHPPHHPPHHPPHPHPHHHHHHHHHHHH", None),
    # H1 and H10 restore one omitted H each, verified against Harvard Instances.
    "H1": Problem("HPH2P2H4PH3P2H2P2HPH3PHPH2P2H2P3HP8H2", -32),
    "H2": Problem("H4PH2PH5P2HP2H2P2HP6HP2HP3HP2H2P2H3PH", -34),
    "H3": Problem("PHPH2PH6P2HPHP2HPH2(PH)2P3H(P2H2)2P2HPHP2HP", -34),
    "H4": Problem("PHPH2P2HPH3P2H2PH2P3H5P2HPH2(PH)2P4HP2(HP)2", -33),
    "H5": Problem("P2HP3HPH4P2H4PH2PH3P2(HP)2HP2HP6H2PH2PH", -32),
    "H6": Problem("H3P3H2PH(PH2)3PHP7HPHP2HP3HP2H6PH", -32),
    "H7": Problem("PHP4HPH3PHPH4PH2PH2P3HPHP3H3(P2H2)2P3H", -32),
    "H8": Problem("PH2PH3PH4P2H3P6HPH2P2H2PHP3H2(PH)2PH2P3", -31),
    "H9": Problem("(PH)2P4(HP)2HP2HPH6P2H3PHP2HPH2P2HPH3P4H", -34),
    "H10": Problem("PH2P6H2P3H3PHP2HPH2(P2H)2P2H2P2H7P2H2", -33),
}
HINT20 = "(HP)2PH2PHP2HPH2P2HPH"
