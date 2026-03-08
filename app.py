"""Streamlit front-end for AI Math Tutor — Milestone 3 & 4."""
import streamlit as st
from PIL import Image
import io
import os
import logging

from utils.image_utils import preprocess_for_ocr, to_bytes, validate_image, estimate_ocr_confidence
from vision.ocr import OCREngine, llm_convert_to_latex
from solver.equation_solver import parse_latex_to_sympy, solve_equation, generate_steps, confidence_score, classify_equation
from checker.mistake_checker import detect_mistakes
from explainer.explanation_generator import generate_explanation

logging.getLogger().setLevel(logging.INFO)

st.set_page_config(
    page_title="AI Math Tutor",
    page_icon="🧮",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_css():
    css_path = os.path.join(os.path.dirname(__file__), "static", "css", "style.css")
    if os.path.exists(css_path):
        with open(css_path, encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

def inject_mathjax():
    st.markdown(
        '<script async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js"></script>',
        unsafe_allow_html=True,
    )

def load_template(filename: str) -> str:
    template_path = os.path.join(os.path.dirname(__file__), "templates", filename)
    if os.path.exists(template_path):
        with open(template_path, encoding="utf-8") as f:
            return f.read()
    return ""

def render_step_content(content: str):
    """Render step content — try LaTeX first, fall back to markdown, then plain text."""
    content = str(content).strip()
    # Detect if it looks like a real math expression (not plain English text)
    looks_like_math = any(c in content for c in ['=', '+', '-', '*', '/', '^', '\\', '{', '_'])
    if looks_like_math:
        try:
            st.latex(content)
            return
        except Exception:
            pass
    # Otherwise just show as markdown (handles plain text like "Linear Equation" cleanly)
    st.markdown(f"**{content}**")


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def _feature_card(icon: str, title: str, desc: str):
    st.markdown(
        f'<div style="background:white;border-radius:12px;padding:1.5rem 1.25rem;text-align:center;box-shadow:0 4px 16px rgba(79,70,229,0.10);border:1px solid #e0e7ff;">'
        f'<div style="font-size:2.2rem;margin-bottom:0.6rem;">{icon}</div>'
        f'<h4 style="margin:0 0 0.4rem 0;color:#1e3a8a;font-size:1.05rem;">{title}</h4>'
        f'<p style="margin:0;color:#64748b;font-size:0.9rem;line-height:1.5;">{desc}</p>'
        f'</div>',
        unsafe_allow_html=True,
    )

def home_page():
    index_html = load_template("index.html")
    if index_html:
        st.markdown(index_html, unsafe_allow_html=True)
    else:
        st.title("🧮 AI Math Tutor")

    st.markdown("### ✨ What Can AI Math Tutor Do?")
    c1, c2, c3, c4 = st.columns(4, gap="medium")
    with c1:
        _feature_card("📸", "Upload Image", "Upload handwritten or printed algebra problems")
    with c2:
        _feature_card("✨", "LaTeX Conversion", "Converts images into perfectly formatted math")
    with c3:
        _feature_card("📝", "Step-by-Step", "Detailed reasoning and structured breakdown")
    with c4:
        _feature_card("🔍", "Mistake Detection", "Highlights common algebra traps and errors")

    st.markdown("<br>", unsafe_allow_html=True)
    st.info("👈 Navigate to the **🧩 Solver** page from the sidebar to get started.")

    with st.expander("📖 How to Use", expanded=False):
        st.markdown(
            """
            1. Go to **🧩 Solver** from the sidebar.
            2. Upload a **JPG or PNG** image of your algebra problem.
            3. Click **🚀 Solve Problem** and let the AI do the work.
            4. View the **LaTeX equation**, **step-by-step solution**, and **mistake detection**.

            > **Tip:** Use a clear, well-lit photo with dark ink on white paper for best results.
            """
        )


def solver_page():
    st.title("🧩 Algebra Problem Solver")
    st.markdown("Upload a **PNG/JPG** image of your algebra problem. The AI will extract, convert, and solve it for you.")
    st.markdown("---")

    # ── Upload & Preview — two always-visible columns ─────────────────────
    col_upload, col_preview = st.columns(2, gap="large")

    with col_upload:
        st.markdown("#### 📤 Upload Your Problem")
        uploaded = st.file_uploader(
            "Drag & drop or browse (JPG / PNG)",
            type=["jpg", "jpeg", "png"],
            help="Upload a clear photo of a handwritten or printed algebra equation.",
        )
        st.caption("— or use your camera below —")
        cam = st.camera_input("Capture from camera")

    # Resolve image source
    img = None
    if uploaded is not None:
        img = Image.open(uploaded)
    elif cam is not None:
        img = Image.open(io.BytesIO(cam.getvalue()))

    with col_preview:
        st.markdown("#### 🖼️ Image Preview")
        if img is not None:
            is_valid, reason = validate_image(img)
            if not is_valid:
                st.error(f"❌ Invalid image: {reason}")
                img = None
            else:
                st.image(img, caption="Uploaded image", use_column_width=True)
        else:
            # Simple placeholder — no multi-line HTML (avoids code-block rendering)
            st.markdown(
                '<div style="border:2px dashed #c7d2fe;border-radius:12px;height:180px;display:flex;align-items:center;justify-content:center;color:#818cf8;font-size:1rem;">📷 Your image will appear here</div>',
                unsafe_allow_html=True,
            )

    st.markdown("---")

    if img is None:
        st.info("📷 Upload or capture an image above, then click **Solve Problem**.")
        return

    if st.button("🚀 Solve Problem", type="primary", use_container_width=True):
        solve_problem_flow(img)


def solve_problem_flow(img: Image.Image):
    # ── Preprocessing ─────────────────────────────────────────────────────
    with st.spinner("🔧 Preprocessing image..."):
        pre = preprocess_for_ocr(img)

    # ── OCR ───────────────────────────────────────────────────────────────
    ocr_engine = OCREngine()
    with st.spinner("🔍 Running OCR..."):
        raw_text = ocr_engine.extract_text(pre)
        math_expr = ocr_engine.extract_math(pre)

    ocr_conf = estimate_ocr_confidence(raw_text)

    # ── LaTeX conversion ──────────────────────────────────────────────────
    with st.spinner("✨ Converting to LaTeX..."):
        latex = llm_convert_to_latex(math_expr, image=to_bytes(pre))

    st.success("✅ Equation recognised!")

    # Metrics row
    m1, m2, m3 = st.columns(3)
    m1.metric("OCR Confidence", f"{ocr_conf}%")

    st.markdown("#### 📐 Recognised Equation (LaTeX)")
    try:
        st.latex(latex)
    except Exception:
        st.markdown(f"`{latex}`")

    # ── Parse ──────────────────────────────────────────────────────────────
    try:
        sym = parse_latex_to_sympy(latex)
    except Exception as e:
        st.error(f"❌ Could not parse the equation: **{e}**")
        with st.expander("🔎 Debug Info", expanded=True):
            st.write(f"**Raw OCR text:** `{raw_text}`")
            st.write(f"**Extracted math:** `{math_expr}`")
            st.write(f"**LaTeX produced:** `{latex}`")
            st.info("The image may have unbalanced parentheses or unusual symbols. Try a clearer image.")
        return

    eq_type = classify_equation(sym)

    # ── Solve ─────────────────────────────────────────────────────────────
    with st.spinner("🧮 Solving equation..."):
        result = solve_equation(sym)
        steps = generate_steps(sym)
        mistakes = detect_mistakes(latex, sym)

    sols = result.get("solutions")
    solve_error = result.get("error")
    solve_conf = confidence_score(sym, sols or [])
    final_ans_str = ", ".join(str(s) for s in sols) if sols else "No real solution found"

    m2.metric("Solver Confidence", f"{solve_conf}%")
    m3.metric("Equation Type", eq_type.capitalize())

    if solve_error and not sols:
        st.warning(f"⚠️ Solver note: {solve_error}")

    st.markdown("---")

    # ── Step-by-Step ──────────────────────────────────────────────────────
    st.markdown("#### 📝 Step-by-Step Breakdown")
    for i, step_tuple in enumerate(steps, start=1):
        title   = step_tuple[0]
        content = step_tuple[1]
        hint    = step_tuple[2] if len(step_tuple) > 2 else ""
        is_last = i == len(steps)
        with st.expander(f"Step {i} — {title}", expanded=(i == 1 or is_last)):
            render_step_content(content)
            if hint:
                st.caption(hint)

    # ── Final Answer ──────────────────────────────────────────────────────
    solution_html = load_template("solution.html")
    if solution_html and "{final_answer}" in solution_html:
        st.markdown(solution_html.replace("{steps_html}", "").replace("{final_answer}", final_ans_str), unsafe_allow_html=True)
    else:
        if sols:
            st.success(f"✅ **Final Answer:** `{final_ans_str}`")
        else:
            st.warning("⚠️ No real solution found for this equation.")

    # ── Explanation ───────────────────────────────────────────────────────
    with st.spinner("🎓 Generating explanation..."):
        explanation = generate_explanation(latex, steps, sols, mistakes=mistakes)

    st.markdown("#### 🎓 Conceptual Explanation")
    st.markdown(explanation)

    # ── Mistake Detection ─────────────────────────────────────────────────
    st.markdown("#### 💡 Mistake Detection & Hints")
    if mistakes:
        st.error("⚠️ Common algebra traps detected:")
        for m in mistakes:
            st.markdown(f"- {m}")
        st.caption("Review highlighted areas and re-check your working.")
    else:
        st.success("✨ No common traps detected — equation structure looks clean!")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    load_css()
    inject_mathjax()

    st.sidebar.title("🧮 AI Math Tutor")
    st.sidebar.markdown("*Image-based Algebra Solver*")
    st.sidebar.markdown("---")
    page = st.sidebar.radio("Navigate", ["🏠 Home", "🧩 Solver"])
    st.sidebar.markdown("---")

    with st.sidebar.expander("ℹ️ About", expanded=False):
        st.markdown(
            "**AI Math Tutor** helps students solve algebra problems from images.\n\n"
            "- Upload a photo of your equation\n"
            "- Get a full step-by-step solution\n"
            "- See mistake detection and hints\n\n"
            "Powered by **EasyOCR**, **SymPy**, and **Hugging Face**."
        )

    if "Home" in page:
        home_page()
    else:
        solver_page()


if __name__ == "__main__":
    main()
