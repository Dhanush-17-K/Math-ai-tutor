"""Symbolic parsing and solving using SymPy — Activity 3.1."""
from sympy import (
    Eq, symbols, simplify, solve, sympify, factor, expand,
    latex as sympy_latex, degree, Poly, sqrt, discriminant
)
from sympy.parsing.latex import parse_latex
import re
import logging

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# OCR cleanup — fix common artefacts before parsing
# ---------------------------------------------------------------------------
def clean_expression(s: str) -> str:
    """Best-effort cleanup of OCR / LaTeX artefacts.

    Fixes applied (in order)
    -------------------------
    1. Strip whitespace, backticks, LaTeX delimiters
    2. Convert LaTeX commands to Python math
    3. Common OCR character swaps
    4. Balance parentheses  ← must happen BEFORE multiplication insertion
    5. Insert '*' where implicit multiplication is intended
    6. Strip any trailing dangling operators
    """
    if not s:
        return s

    s = s.strip().strip('`')

    # 1. Strip LaTeX math delimiters
    for delim in ('$$', '$', r'\[', r'\]', r'\(', r'\)'):
        s = s.replace(delim, '')

    # 2. LaTeX command conversions
    s = re.sub(r'\\(cdot|times)', '*', s)
    s = re.sub(r'\\left|\\right', '', s)
    s = re.sub(r'\\frac\{([^}]*)\}\{([^}]*)\}', r'(\1)/(\2)', s)
    s = re.sub(r'\\[a-zA-Z]+', '', s)   # strip remaining \commands

    # 3. OCR character swaps
    s = s.replace('X', 'x').replace('\u00d7', '*').replace('\u00f7', '/')
    s = s.replace('\u00bd', '(1/2)').replace('^', '**')

    # 4. Balance parentheses FIRST (before * insertion so we don't get "3*)")
    open_count  = s.count('(')
    close_count = s.count(')')
    if close_count > open_count:
        # Remove excess closing parens from the right
        excess = close_count - open_count
        tmp = list(s)
        removed = 0
        for i in range(len(tmp) - 1, -1, -1):
            if tmp[i] == ')' and removed < excess:
                tmp[i] = ''
                removed += 1
        s = ''.join(tmp)
    elif open_count > close_count:
        # Try appending missing ) only if it looks right; otherwise strip excess ( from left
        diff = open_count - close_count
        # Heuristic: if there are more than 1 extra (, strip from the left
        if diff > 1:
            tmp = list(s)
            removed = 0
            for i in range(len(tmp)):
                if tmp[i] == '(' and removed < diff:
                    tmp[i] = ''
                    removed += 1
            s = ''.join(tmp)
        else:
            s = s + ')' * diff

    # 5. Insert multiplication operator where implicitly intended
    s = re.sub(r'(?<=\d)(?=[A-Za-z(])', '*', s)      # 2x → 2*x,  2( → 2*(
    s = re.sub(r'(?<=[a-zA-Z])(?=\()', '*', s)        # x( → x*(
    s = re.sub(r'(?<=\))(?=[A-Za-z0-9(])', '*', s)    # )x → )*x,  )( → )*(  ← was missing!

    # 6. Strip trailing dangling operators  (e.g. "3*x-" or "x*")
    s = re.sub(r'[\+\-\*/]+\s*$', '', s).strip()

    return s




# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------
def parse_latex_to_sympy(latex_str: str):
    """Attempt to parse LaTeX string into a SymPy Eq or expression.

    Returns Eq for equations or a sympy expression for standalone expressions.
    """
    # Pre-clean the full expression (handles single expressions / non-equation OCR output)
    latex_str = clean_expression(latex_str or "")
    if not latex_str:
        raise ValueError("Empty expression after cleaning.")

    try:
        if "=" in latex_str:
            left_s, right_s = latex_str.split("=", 1)
            # Clean each side independently so per-side unbalanced parens are also fixed
            left_s_clean  = clean_expression(left_s.strip())
            right_s_clean = clean_expression(right_s.strip())
            try:
                left  = parse_latex(left_s_clean)
                right = parse_latex(right_s_clean)
                return Eq(left, right)
            except Exception:
                pass
            try:
                left  = sympify(left_s_clean)
                right = sympify(right_s_clean)
                return Eq(left, right)
            except Exception:
                pass
        try:
            expr = parse_latex(latex_str)
            return expr
        except Exception:
            pass
    except Exception as e:
        logger.exception("LaTeX parsing failed: %s", e)

    # Final fallback: sympify on the cleaned string
    try:
        if "=" in latex_str:
            left_s, right_s = latex_str.split("=", 1)
            left  = sympify(clean_expression(left_s.strip()))
            right = sympify(clean_expression(right_s.strip()))
            return Eq(left, right)
        return sympify(latex_str)
    except Exception as e:
        logger.exception("Heuristic sympify failed: %s", e)
        raise


    # Heuristic cleanup for common OCR outputs / simple LaTeX
    s = latex_str or ""
    s = s.replace('^', '**')
    s = s.replace('X', 'x')
    s = s.replace('\u00bd', '1/2')
    s = re.sub(r"(?<=\d)(?=[A-Za-z(])", "*", s)
    s = re.sub(r"(?<=\))(?![\s*])(?=[A-Za-z0-9(])", "*", s)
    s = s.strip()
    if not s:
        raise ValueError("Empty expression")

    try:
        if "=" in s:
            left_s, right_s = s.split('=', 1)
            left = sympify(left_s.strip())
            right = sympify(right_s.strip())
            return Eq(left, right)
        expr = sympify(s)
        return expr
    except Exception as e:
        logger.exception("Heuristic sympify failed: %s", e)
        raise


# ---------------------------------------------------------------------------
# Equation Type Classification  (Activity 3.1)
# ---------------------------------------------------------------------------
def classify_equation(sym) -> str:
    """Return 'linear', 'quadratic', 'expression', or 'other'."""
    try:
        if isinstance(sym, Eq):
            expr = sym.lhs - sym.rhs
        else:
            expr = sym
        syms = list(expr.free_symbols)
        if not syms:
            return "constant"
        x = syms[0]
        p = Poly(expand(expr), x)
        deg = p.degree()
        if deg == 1:
            return "linear"
        elif deg == 2:
            return "quadratic"
        elif deg > 2:
            return "polynomial"
        return "other"
    except Exception:
        return "other"


# ---------------------------------------------------------------------------
# Solving  (Activity 3.1)
# ---------------------------------------------------------------------------
def solve_equation(sym) -> dict:
    """Solve an equation or expression. Returns dict with solutions and optional error."""
    try:
        if isinstance(sym, Eq):
            syms = list(sym.free_symbols)
            if not syms:
                return {"solutions": [], "error": "No symbol to solve for"}
            solutions = solve(sym, syms[0])
            return {"solutions": solutions}

        syms = list(sym.free_symbols)
        if syms:
            solutions = solve(sym, syms[0])
            return {"solutions": solutions}

        return {"solutions": []}
    except Exception as e:
        logger.exception("Solving failed: %s", e)
        return {"solutions": [], "error": f"Could not solve: {e}"}


# ---------------------------------------------------------------------------
# Confidence Scoring  (Activity 3.4)
# ---------------------------------------------------------------------------
def confidence_score(sym, solutions: list) -> int:
    """Return a 0-100 confidence estimate for the parse + solve pipeline."""
    if sym is None:
        return 0
    score = 40  # base: parsed successfully
    if isinstance(sym, Eq):
        score += 20  # bonus: recognised as equation
    if solutions:
        score += 30  # bonus: found at least one solution
        if all(s.is_real for s in solutions if hasattr(s, 'is_real')):
            score += 10  # bonus: all solutions are real numbers
    return min(score, 100)


# ---------------------------------------------------------------------------
# Step Generation  (Activity 3.3)
# ---------------------------------------------------------------------------
def generate_steps(sym_input) -> list:
    """Generate rich step-by-step solution using SymPy transformations.

    Returns list of (title, latex_or_text, explanation) tuples.
    """
    steps = []
    eq_type = classify_equation(sym_input)

    try:
        if isinstance(sym_input, Eq):
            L, R = sym_input.lhs, sym_input.rhs

            # Step 1 — Original
            steps.append(("Original Equation", sympy_latex(sym_input),
                           "This is the problem as recognised from your image."))

            # Step 2 — Identify type
            steps.append(("Identify Equation Type", eq_type.capitalize() + " Equation",
                           f"This is a **{eq_type}** equation. "
                           + ("It has exactly one solution." if eq_type == "linear"
                              else "It may have up to two solutions." if eq_type == "quadratic"
                              else "Solving by isolating the variable.")))

            # Step 3 — Expand/simplify both sides
            Ls = expand(L)
            Rs = expand(R)
            if Ls != L or Rs != R:
                steps.append(("Expand & Simplify", sympy_latex(Eq(Ls, Rs)),
                               "Expand any brackets or distribute multiplication across terms."))

            # Step 4 — Rearrange: move all to left side
            expr = simplify(Ls - Rs)
            steps.append(("Rearrange (move all terms to one side)", sympy_latex(expr) + " = 0",
                           "Subtract the right-hand side from both sides so we have everything on the left."))

            # Step 5 — Quadratic: show discriminant / factoring
            if eq_type == "quadratic":
                syms = list(sym_input.free_symbols)
                if syms:
                    x = syms[0]
                    try:
                        disc = discriminant(Poly(expr, x))
                        disc_latex = sympy_latex(disc)
                        if disc > 0:
                            disc_hint = "Discriminant > 0 → two distinct real solutions."
                        elif disc == 0:
                            disc_hint = "Discriminant = 0 → exactly one real (repeated) solution."
                        else:
                            disc_hint = "Discriminant < 0 → no real solutions (complex roots)."
                        steps.append(("Check Discriminant", f"\\Delta = {disc_latex}",
                                       disc_hint))
                        factored = factor(expr)
                        if factored != expr:
                            steps.append(("Factor the Quadratic", sympy_latex(factored) + " = 0",
                                           "Factor the expression to find the roots directly."))
                    except Exception:
                        pass

            # Step 6 — Solve
            sol = solve(sym_input)
            sol_str = ", ".join(sympy_latex(s) for s in sol) if sol else "No solution"
            steps.append(("Solve for Variable", sol_str,
                           "Apply the final step to isolate the variable and read off the solution(s)."))
            return steps

        # Pure expression
        steps.append(("Original Expression", sympy_latex(sym_input),
                       "This is the expression recognised from your image."))
        simp = simplify(sym_input)
        if simp != sym_input:
            steps.append(("Simplified", sympy_latex(simp),
                           "Simplify the expression by combining like terms."))
        syms = list(sym_input.free_symbols)
        if syms:
            sol = solve(sym_input, syms[0])
            sol_str = ", ".join(sympy_latex(s) for s in sol) if sol else "No solution"
            steps.append(("Solve (set = 0)", sol_str,
                           "Find values of the variable that make the expression equal to zero."))
        return steps

    except Exception as e:
        logger.exception("Generating steps failed: %s", e)
        return [("Original", str(sym_input), ""), ("Error", str(e), "Check the equation format.")]
