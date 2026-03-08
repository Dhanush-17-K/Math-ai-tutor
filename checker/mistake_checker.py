"""Rule-based mistake detection for algebra problems — Activity 3.2.

Checks performed
----------------
* Sign / double-sign errors
* Missing multiplication operator (OCR artefact)
* Unbalanced parentheses
* Distribution mistakes (parenthesis expansion mismatches)
* Sign / transposition errors after moving terms
* Arithmetic traps (coefficient errors, multiply-by-zero)
* Factorization validation for quadratics
* Zero-division risk
* Constant contradiction (e.g. 3 = 5)
"""
import re
import logging

from sympy import (
    simplify, Eq, expand, denom, Poly, factor,
    discriminant, symbols, Number, solve
)

logger = logging.getLogger(__name__)


def detect_mistakes(latex_str: str, sym_obj) -> list[str]:
    """Return a list of detected mistake strings (empty list = no issues)."""
    mistakes: list[str] = []

    # 1. LaTeX-level textual checks
    try:
        mistakes.extend(_check_latex_patterns(latex_str))
    except Exception:
        pass

    # 2. SymPy-level symbolic checks
    try:
        if isinstance(sym_obj, Eq):
            mistakes.extend(_check_equation(sym_obj))
        else:
            mistakes.extend(_check_expression(sym_obj))
    except Exception as exc:
        logger.exception("Symbolic mistake detection failed: %s", exc)

    return mistakes


# ---------------------------------------------------------------------------
# LaTeX / text-level checks
# ---------------------------------------------------------------------------
def _check_latex_patterns(latex_str: str) -> list[str]:
    issues = []
    if not latex_str:
        return issues

    # Double sign: something like "+-" or "-+"
    if re.search(r"[+\-]{2,}", latex_str):
        issues.append(
            "**Sign Error** — Double sign detected (e.g. `+-` or `--`). "
            "Remember: two negatives make a positive. Simplify signs before solving."
        )

    # Missing operator between number and variable (OCR artefact)
    if re.search(r"\d\s+[a-zA-Z]", latex_str):
        issues.append(
            "**Missing Operator** — A number and variable appear separated by a space "
            "(e.g. `2 x`). Always write `2x` or `2*x` to avoid ambiguity."
        )

    # Unbalanced parentheses
    depth = 0
    for ch in latex_str:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if depth < 0:
            issues.append("**Parenthesis Error** — More `)` than `(` found. Check your bracket pairing.")
            break
    if depth > 0:
        issues.append("**Parenthesis Error** — More `(` than `)` found. Did you forget a closing bracket?")

    return issues


# ---------------------------------------------------------------------------
# SymPy-level checks for equations
# ---------------------------------------------------------------------------
def _check_equation(eq: Eq) -> list[str]:
    issues = []
    L, R = eq.lhs, eq.rhs

    # --- Distribution / expansion check ---
    try:
        exp_L = expand(L)
        exp_R = expand(R)
        if simplify(exp_L - L) != 0:
            issues.append(
                "**Distribution Error** — The left side may not be fully expanded. "
                "Remember to multiply every term inside the brackets (e.g. `2(x+3) = 2x + 6`)."
            )
        if simplify(exp_R - R) != 0:
            issues.append(
                "**Distribution Error** — The right side may not be fully expanded. "
                "Double-check multiplication over parentheses."
            )
    except Exception:
        pass

    # --- Sign / transposition check ---
    try:
        combined = simplify(L - R)
        s = str(combined)
        neg_count = s.count("-")
        pos_count = s.count("+")
        if neg_count > pos_count + 2:
            issues.append(
                "**Sign / Transposition Error** — Many negative terms detected after rearranging. "
                "When moving a term across the `=` sign, always flip its sign "
                "(e.g. `+3` becomes `-3`)."
            )
    except Exception:
        pass

    # --- Arithmetic trap: coefficient error ---
    try:
        syms = list(eq.free_symbols)
        if syms:
            x = syms[0]
            expr = expand(L - R)
            coeffs = Poly(expr, x).all_coeffs() if expr.free_symbols else []
            if coeffs and coeffs[0] == 0 and len(coeffs) > 1:
                issues.append(
                    "**Coefficient Error** — The leading coefficient is zero, which may mean "
                    "like terms weren't combined correctly."
                )
    except Exception:
        pass

    # --- Factorization check for quadratics ---
    try:
        syms = list(eq.free_symbols)
        if syms:
            x = syms[0]
            expr = expand(L - R)
            try:
                p = Poly(expr, x)
                if p.degree() == 2:
                    disc = discriminant(p)
                    if disc < 0:
                        issues.append(
                            "**Factorization Trap** — The discriminant is negative, so this "
                            "quadratic has no real roots. It cannot be factored over the reals."
                        )
            except Exception:
                pass
    except Exception:
        pass

    # --- Zero-division risk ---
    try:
        for side in (L, R):
            d = denom(side)
            if d != 1 and d.free_symbols:
                issues.append(
                    f"**Division by Variable** — The denominator `{d}` contains a variable. "
                    "Always check that the denominator is never zero for your solution."
                )
                break
    except Exception:
        pass

    # --- Constant contradiction (e.g. 3 = 5) ---
    try:
        if not L.free_symbols and not R.free_symbols:
            val = simplify(L - R)
            if val != 0:
                issues.append(
                    f"**No-Solution Contradiction** — The equation reduces to `{L} = {R}`, "
                    "which is always false. There is no solution."
                )
    except Exception:
        pass

    return issues


# ---------------------------------------------------------------------------
# SymPy-level checks for standalone expressions
# ---------------------------------------------------------------------------
def _check_expression(expr) -> list[str]:
    issues = []
    try:
        simplified = simplify(expr)
        if simplified == 0 and expr != 0:
            issues.append(
                "**Zero Expression** — The expression simplifies to zero. "
                "Verify the OCR/LaTeX conversion is correct."
            )
    except Exception as exc:
        issues.append(
            f"**Parse Warning** — Expression could not be simplified: `{exc}`. "
            "Check the OCR/LaTeX output."
        )
    return issues
