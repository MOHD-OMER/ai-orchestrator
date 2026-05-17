"""core/task_classifier.py — Detects task type from user message."""

import re


TASK_PATTERNS = {
    "coding": [
        r"\b(code|function|class|debug|error|bug|implement|script|program)\b",
        r"\b(python|javascript|typescript|java|c\+\+|rust|sql|html|css)\b",
        r"```",
        r"\b(fix|refactor|optimize|write a function|write code)\b",
    ],
    "math": [
        r"\b(calculate|compute|solve|equation|integral|derivative|matrix)\b",
        r"\b(math|algebra|calculus|statistics|probability|formula)\b",
        r"[\d]+\s*[\+\-\*\/\^]\s*[\d]+",
        r"\b(what is \d|\d+\s*[+\-*/])\b",
    ],
    "complex_reasoning": [
        r"\b(analyze|analyse|compare|evaluate|assess|critique|argue)\b",
        r"\b(why|explain in depth|elaborate|reasoning|logic|think through)\b",
        r"\b(pros and cons|advantages|disadvantages|trade-offs)\b",
        r"\b(step by step|break down|in detail)\b",
    ],
    "long_document": [
        r"\b(summarize|summarise|document|report|article|paper|essay)\b",
        r"\b(this document|the following text|read this|review this)\b",
    ],
    "creative_writing": [
        r"\b(write a story|poem|creative|fictional|narrative|blog post)\b",
        r"\b(write me a|compose|draft|creative writing)\b",
    ],
    "private_sensitive": [
        r"\b(password|secret|private|confidential|personal|sensitive)\b",
        r"\b(my salary|my address|my ssn|my credit card|bank account)\b",
        r"\b(don't share|keep private|local only|offline)\b",
    ],
    "arabic": [
        r"[\u0600-\u06FF]",   # Arabic unicode range
        r"\b(arabic|عربي|بالعربي)\b",
    ],
    "vision": [
        r"\b(image|picture|photo|screenshot|diagram|chart|figure)\b",
        r"\b(what do you see|describe the image|look at this)\b",
    ],
    "fast_response": [
        r"\b(quickly|fast|brief|short|tldr|in one sentence)\b",
        r"^.{1,60}$",   # very short messages
    ],
    "simple_qa": [
        r"^(what|who|where|when|which|how many|how much)\b",
        r"\?$",
    ],
}

TASK_PRIORITY = [
    "private_sensitive",   # check privacy first — always use local
    "arabic",
    "vision",
    "coding",
    "math",
    "complex_reasoning",
    "creative_writing",
    "long_document",
    "fast_response",
    "simple_qa",
]


def classify_task(text: str) -> str:
    """
    Classify the task type from user message.
    Returns one of the task types defined in TASK_PATTERNS.
    """
    text_lower = text.lower()

    # Check by priority order
    for task in TASK_PRIORITY:
        patterns = TASK_PATTERNS.get(task, [])
        for pattern in patterns:
            if re.search(pattern, text_lower, re.IGNORECASE):
                return task

    # Count tokens — long input → long_document treatment
    if len(text.split()) > 500:
        return "long_document"

    return "simple_qa"


def classify_with_confidence(text: str) -> dict:
    """Return task classification with match counts per category."""
    text_lower = text.lower()
    scores = {}

    for task, patterns in TASK_PATTERNS.items():
        score = sum(
            1 for p in patterns
            if re.search(p, text_lower, re.IGNORECASE)
        )
        if score > 0:
            scores[task] = score

    if not scores:
        task = "long_document" if len(text.split()) > 500 else "simple_qa"
        return {"task": task, "confidence": "low", "scores": {}}

    # Override: private always wins if detected
    if "private_sensitive" in scores:
        return {"task": "private_sensitive", "confidence": "high", "scores": scores}

    # Use the same priority order as classify_task (not raw max score)
    best = "simple_qa"
    for task in TASK_PRIORITY:
        if task in scores:
            best = task
            break

    confidence = "high" if scores[best] >= 2 else "medium" if scores[best] == 1 else "low"

    return {"task": best, "confidence": confidence, "scores": scores}
