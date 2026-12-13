"""Answer grouping from the locked MATH replay, independent of gold labels."""
import math
from fractions import Fraction
import re


def normalize(text):
    if text is None:
        return None
    text = str(text)

    def argument(i):
        while i < len(text) and text[i].isspace():
            i += 1
        if i >= len(text):
            raise ValueError('Missing TeX argument')
        if text[i] == '{':
            start = i+1; depth = 1; i += 1
            while i < len(text):
                if text[i] == '{': depth += 1
                elif text[i] == '}':
                    depth -= 1
                    if depth == 0:
                        return normalize(text[start:i]), i+1
                i += 1
            raise ValueError('Unbalanced TeX group')
        if text[i] == '\\':
            return command(i)
        return text[i], i+1

    def command(i):
        match = re.match(r'\\[A-Za-z]+',text[i:])
        if match is None:
            return text[i:i+2],min(len(text),i+2)
        name=match.group();j=i+len(name)
        if name in ('\\frac','\\dfrac','\\tfrac'):
            left,j=argument(j);right,j=argument(j)
            return '\\frac{'+left+'}{'+right+'}',j
        if name=='\\sqrt':
            while j<len(text) and text[j].isspace():j+=1
            index=''
            if j<len(text) and text[j]=='[':
                end=text.find(']',j+1)
                if end<0:raise ValueError('Unbalanced root index')
                index=text[j:end+1];j=end+1
            value,j=argument(j)
            return '\\sqrt'+index+'{'+value+'}',j
        return name,j

    output=[];i=0
    try:
        while i<len(text):
            if text[i]=='\\':
                value,i=command(i);output.append(value)
            else:output.append(text[i]);i+=1
        return ''.join(output)
    except (ValueError,RecursionError):
        return text
TAG_RE = re.compile(r"</?[A-Za-z_][A-Za-z0-9_]*>")

# Models sometimes wrap the answer in chat-ish tags (``<answer>30.</answer>``,
# ``<answer>30<answer>``).  The tag text is not part of the answer.
THE_ANSWER = re.compile(r"the\s+answer\s+is\b[:\s]*", re.IGNORECASE)
BOXED = re.compile(r"\\boxed\s*\{")
FINAL_ANS = re.compile(r"(?:final answer|answer)\s*(?:is|:)\s*", re.IGNORECASE)


def _strip_wrapping(text: str) -> str:
    s = text.strip()
    s = s.strip(" \t\n")
    # cut at the first hard stop after the answer
    for stop in ["\n", ". ", ";", ",\n"]:
        idx = s.find(stop)
        if idx > 0:
            s = s[:idx]
    s = s.strip()
    s = s.rstrip(".,;:")
    return s


def extract_answer(text: str, dataset: str) -> str | None:
    """Extract a candidate answer, with any chat-style tag wrapper removed."""
    ans = _extract_answer_raw(text, dataset)
    if ans is None:
        return None
    ans = TAG_RE.sub("", ans).strip().strip(".,;:").strip()
    return ans or None


def _extract_answer_raw(text: str, dataset: str) -> str | None:
    """Extract a candidate answer.  Never raises; returns None when nothing found."""
    if text is None:
        return None
    t = text.replace("\u00a0", " ")
    if dataset == "math500":
        # prefer the last \boxed{...} with balanced braces
        idx = t.rfind("\\boxed")
        while idx != -1:
            brace = t.find("{", idx)
            if brace != -1:
                depth = 0
                for j in range(brace, len(t)):
                    if t[j] == "{":
                        depth += 1
                    elif t[j] == "}":
                        depth -= 1
                        if depth == 0:
                            return t[brace + 1:j].strip()
                        if depth < 0:
                            break
            idx = t.rfind("\\boxed", 0, idx)
        m = list(re.finditer(r"\\fbox\s*\{", t))
        for mm in reversed(m):
            brace = mm.end() - 1
            depth = 0
            for j in range(brace, len(t)):
                if t[j] == "{":
                    depth += 1
                elif t[j] == "}":
                    depth -= 1
                    if depth == 0:
                        return t[brace + 1:j].strip()
    matches = list(THE_ANSWER.finditer(t))
    if matches:
        return _strip_wrapping(t[matches[-1].end():])
    matches = list(FINAL_ANS.finditer(t))
    if matches:
        return _strip_wrapping(t[matches[-1].end():])
    # an explicit \boxed{...} outranks the "last number" heuristic (GSM8K answers
    # are often stated as "will pay \boxed{255} dollars over 3 months", where the
    # last number is a distractor).
    if dataset != "math500":
        idx = t.rfind("\\boxed")
        while idx != -1:
            brace = t.find("{", idx)
            if brace != -1:
                depth = 0
                for j in range(brace, len(t)):
                    if t[j] == "{":
                        depth += 1
                    elif t[j] == "}":
                        depth -= 1
                        if depth == 0:
                            return t[brace + 1:j].strip()
                        if depth < 0:
                            break
            idx = t.rfind("\\boxed", 0, idx)

    # last number as a last resort (GSM8K only; MATH requires boxed/answer line)
    if dataset != "math500":
        nums = re.findall(r"-?\d[\d,]*\.?\d*", t)
        if nums:
            return nums[-1]
    return None

NUM_RE = re.compile(r"-?\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?")


CURRENCY_WORDS = re.compile(
    r"(?i)\b(?:dollars?|cents?|usd|eur|euros?|pounds?|sterling|yuan|rmb|yen)\b")
CURRENCY_SYMBOLS = "€£¥₹$"


def _strip_decorations(t: str) -> str:
    """Remove currency symbols/words and stray unit decorations around a number."""
    t = CURRENCY_WORDS.sub("", t)
    # the escaped LaTeX dollar must be removed before the bare "$" symbol
    t = t.replace("\\$", "")
    for sym in CURRENCY_SYMBOLS:
        t = t.replace(sym, "")
    t = t.strip()
    t = t.strip(" .")
    # a leading "about"/"approx" style word before a bare number
    t = re.sub(r"(?i)^(?:about|approximately|approx\.?|roughly|~)\s*", "", t)
    return t.strip()


def _as_number_clean(t: str) -> Fraction | None:
    t = t.strip()
    t = TAG_RE.sub("", t).strip()
    t = re.sub(r"\\text\s*\{([^{}]*)\}", r"\1", t)
    for d in ("\\(", "\\)", "\\[", "\\]", "$$"):
        t = t.replace(d, "")
    t = t.strip()
    t = t.replace(",", "")
    t = t.replace("\\left", "").replace("\\right", "")
    t = t.replace("\\!", "").replace("\\,", "").replace("\\ ", "")
    t = t.replace("−", "-").replace("–", "-").replace("—", "-")
    t = t.strip()
    t = re.sub(r"^(?:x|n|ans|answer)\s*=\s*", "", t, flags=re.IGNORECASE)
    t = t.strip()
    pct = t.endswith("\\%") or t.endswith("%")
    if pct:
        t = t[:-2] if t.endswith("\\%") else t[:-1]
        t = t.strip()
    frac = re.fullmatch(r"\\frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", t)
    if frac:
        a, b = as_number(frac.group(1)), as_number(frac.group(2))
        if a is not None and b not in (None, 0):
            val = a / b
            return val / 100 if pct else val
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)", t)
    if m:
        b = Fraction(m.group(2))
        if b != 0:
            val = Fraction(m.group(1)) / b
            return val / 100 if pct else val
    m = re.fullmatch(r"-?\d+(?:\.\d+)?", t)
    if m:
        val = Fraction(t)
        return val / 100 if pct else val
    return None


def as_number(s: str) -> Fraction | None:
    if s is None:
        return None
    t = s.strip()
    if re.fullmatch(r"[-+]?\.\d+", t):
        t = t.replace(".", "0.", 1) if not t.startswith(("-.", "+.")) else t[:1] + "0" + t[1:]
    if not t:
        return None
    for cand in (t, _strip_decorations(t)):
        val = _as_number_clean(cand)
        if val is not None:
            return val
    return None

def _latex_prepare(s: str) -> str:
    t = s.strip()
    # parenthesised LaTeX wrappers and a stray "}" left by a truncated boxed capture
    t = re.sub(r"^\\\(\s*|\s*\\\)$", "", t)
    t = t.lstrip("}").strip()
    t = t.strip("$").strip()
    t = t.replace("\\left", "").replace("\\right", "")
    t = t.replace("\\,", "").replace("\\!", "").replace("\\;", "").replace("\\ ", "")
    t = t.replace("\\displaystyle", "").replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    t = t.replace("\\cdot", "*").replace("\\times", "*")
    t = t.replace("\\div", "/")
    t = t.replace("−", "-").replace("–", "-")
    t = t.replace("\\pi", "pi")
    t = t.replace("\\infty", "oo")
    t = re.sub(r"\\text\s*\{([^{}]*)\}", r"\1", t)
    t = re.sub(r"\\mathrm\s*\{([^{}]*)\}", r"\1", t)
    t = re.sub(r"\\mbox\s*\{([^{}]*)\}", r"\1", t)
    t = t.replace("\\%", "%").replace("\\$", "")
    # A degree sign is a unit marker in these answers.  Converting it to radians
    # made every "145^{\circ}" gold mismatch a plain "145" prediction, which is
    # wrong: the model's answer is the same angle.
    t = re.sub(r"\^\s*\{?\s*\\circ\s*\}?", "", t)
    t = t.replace("\\circ", "").replace("\u00b0", "")
    t = t.replace("%", "").replace("\\%", "")
    t = t.rstrip(".")
    return t


def canonical(answer: str, dataset: str) -> str:
    """Canonical key used for voting; two texts with the same key are one vote."""
    if answer is None:
        return ""
    t = answer.strip()
    if dataset == "gsm8k":
        num = as_number(t)
        if num is not None:
            f = Fraction(num)
            return str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"
        return re.sub(r"\s+", "", t).lower()
    t2 = _latex_prepare(t)
    t2 = re.sub(r"\s+", "", t2)
    return t2.lower()



def answer_key(text):
    answer = extract_answer(text, "math500")
    if not answer:
        return ""
    normalized = normalize(answer)
    if "%" not in answer:
        numeric = as_number(normalized)
        if numeric is not None and not any(c in normalized for c in ",[]()<>"):
            return str(numeric)
    return canonical(normalized, "math500")
