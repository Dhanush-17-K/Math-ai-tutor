# AI Math Tutor — Open-Source Image-Based Algebra Solver

An open-source Streamlit application that solves handwritten or printed algebra problems from images. It uses a **fully local pipeline** without requiring paid API keys like OpenAI or Google Gemini.

## Architecture & Features

This project replaces traditional cloud APIs with a local open-source stack:

*   **Frontend**: Streamlit for UI and image capture (file upload or camera).
*   **Vision & OCR**: EasyOCR (or Tesseract) + OpenCV for image preprocessing and raw text extraction.
*   **Parser & Latex Conversion**: Custom robust regex-based heuristics to extract math expressions from messy OCR outputs, without LLMs.
*   **Math Engine**: SymPy for symbolic parsing, solving, and generating step-by-step algebraic transformations.
*   **Mistake Checker**: Rule-based Python heuristics to test for distribution errors, sign errors, and zero-division risks.
*   **Explainer**: Local HuggingFace Text2Text model (`google/flan-t5-base`) running on CPU to generate student-friendly explanations, with a robust template-based fallback.

## Setup & Installation

1.  **Clone the repository**
2.  **Create a Virtual Environment (Optional but recommended)**:
    ```bash
    python -m venv venv
    venv\Scripts\activate  # Windows
    # source venv/bin/activate  # macOS/Linux
    ```
3.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```
    *(Note: EasyOCR will automatically download its model weights on first run. The HuggingFace `flan-t5-base` model (~300MB) will automatically download on the first explanation request.)*

4.  **Run the application**:
    ```bash
    streamlit run app.py
    ```

## Notes

- **No API Keys Required:** All API key dependencies (`OPENAI_API_KEY`, `GEMINI_API_KEY`) have been completely removed.
- **Privacy:** Since all models run locally, no student data or images are sent to third-party cloud services.
