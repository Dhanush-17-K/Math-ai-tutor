"""Step-by-step math explanation generator — Activity 3.3.

Model preference order (all free, no API key required):
  1. google/flan-t5-base  — very fast, ~300 MB, runs on CPU in seconds
  2. Fallback: rule-based template explanations (always available)
"""
import logging
import re

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Step-type icon mapping
# ---------------------------------------------------------------------------
_STEP_ICONS = {
    "original": "📋",
    "identify": "🔍",
    "expand": "📐",
    "simplif": "✂️",
    "rearrange": "↔️",
    "check": "🧮",
    "factor": "🔢",
    "solve": "✅",
    "error": "❌",
    "default": "➡️",
}

def _icon_for(title: str) -> str:
    title_lower = title.lower()
    for key, icon in _STEP_ICONS.items():
        if key in title_lower:
            return icon
    return _STEP_ICONS["default"]


# ---------------------------------------------------------------------------
# Try to load a local Hugging Face model (optional dependency)
# ---------------------------------------------------------------------------
_pipe = None
_MODEL_NAME = "google/flan-t5-base"


def _load_pipeline():
    """Lazily load the HuggingFace text2text pipeline."""
    global _pipe
    if _pipe is not None:
        return _pipe
    try:
        from transformers import pipeline  # type: ignore
        logger.info("Loading HuggingFace model '%s'…", _MODEL_NAME)
        _pipe = pipeline(
            "text2text-generation",
            model=_MODEL_NAME,
            tokenizer=_MODEL_NAME,
            max_new_tokens=256,
            device=-1,
        )
        logger.info("HuggingFace model loaded successfully.")
    except Exception as exc:
        logger.warning("Could not load HuggingFace model: %s — using template fallback.", exc)
        _pipe = None
    return _pipe


# ---------------------------------------------------------------------------
# Public API  (Activity 3.3)
# ---------------------------------------------------------------------------
def generate_explanation(latex_str: str, steps: list, solutions,
                         mistakes: list | None = None) -> str:
    """Return a student-friendly step-by-step explanation string.

    Parameters
    ----------
    latex_str : str
        The detected LaTeX / math expression.
    steps : list of (title, content, explanation) OR (title, content) tuples
        Output of ``solver.equation_solver.generate_steps``.
    solutions : list or None
        Output of ``solver.equation_solver.solve_equation``["solutions"].
    mistakes : list[str] | None
        Optional list from ``checker.mistake_checker.detect_mistakes``.
        If provided, correction hints are woven into the explanation.
    """
    pipe = _load_pipeline()
    if pipe is not None:
        return _llm_explanation(pipe, latex_str, steps, solutions, mistakes or [])
    return _template_explanation(latex_str, steps, solutions, mistakes or [])


# ---------------------------------------------------------------------------
# LLM-based explanation
# ---------------------------------------------------------------------------
def _build_prompt(latex_str: str, steps: list, solutions) -> str:
    steps_text = "\n".join(
        f"  Step {i + 1} ({t}): {c}" for i, (t, c, *_) in enumerate(steps)
    )
    sol_text = ", ".join(str(s) for s in solutions) if solutions else "No solution found"
    return (
        f"You are a friendly math tutor. Explain the following algebra problem "
        f"step by step in simple language for a student.\n\n"
        f"Problem: {latex_str}\n"
        f"Solution steps:\n{steps_text}\n"
        f"Final answer: {sol_text}\n\n"
        f"Write a clear, encouraging explanation:"
    )


def _llm_explanation(pipe, latex_str: str, steps: list, solutions, mistakes: list) -> str:
    try:
        prompt = _build_prompt(latex_str, steps, solutions)
        result = pipe(prompt)
        if isinstance(result, list) and result:
            text = result[0].get("generated_text", "")
        else:
            text = str(result)
        return text.strip() if text.strip() else _template_explanation(latex_str, steps, solutions, mistakes)
    except Exception as exc:
        logger.exception("LLM explanation failed: %s", exc)
        return _template_explanation(latex_str, steps, solutions, mistakes)


# ---------------------------------------------------------------------------
# Template-based fallback  (Activity 3.3 — rich Markdown with icons)
# ---------------------------------------------------------------------------
def _template_explanation(latex_str: str, steps: list, solutions,
                           mistakes: list) -> str:
    lines = [
        f"### 📐 Problem: `{latex_str}`\n",
        "Let's walk through this together, step by step:\n",
    ]

    for i, step_tuple in enumerate(steps, start=1):
        # Support both 2-tuple (title, content) and 3-tuple (title, content, explanation)
        title = step_tuple[0]
        content = step_tuple[1]
        explanation = step_tuple[2] if len(step_tuple) > 2 else ""

        icon = _icon_for(title)
        lines.append(f"**{icon} Step {i} — {title}**")
        lines.append(f"> `{content}`")
        if explanation:
            lines.append(f"\n_{explanation}_")
        lines.append("")

    # Weave in mistake hints after steps if provided
    if mistakes:
        lines.append("\n---")
        lines.append("#### ⚠️ Watch Out For These Common Traps:\n")
        for m in mistakes:
            lines.append(f"- {m}")
        lines.append("")

    if solutions:
        sol_str = ", ".join(str(s) for s in solutions)
        lines.append(f"\n---\n### ✅ Final Answer: `{sol_str}`")
        lines.append(
            "\nGreat work! 🎉 Always verify your answer by substituting it back "
            "into the original equation to confirm both sides are equal."
        )
    else:
        lines.append(
            "\n---\n### ⚠️ No Numeric Solution Found\n"
            "Check if the equation is valid. It may have no real solutions, "
            "or the image OCR may have introduced an error."
        )

    return "\n".join(lines)
