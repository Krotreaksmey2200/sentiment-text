# Technical Report: Advanced Sentiment Analysis Pipeline
**Project Title:** Multi-Model Sentiment Analysis with Hybrid Feature Engineering and GUI Integration  
**Course:** NLP Mini-Project 2  
**Date:** May 23, 2026

---

## 1. Project Objective
The primary goal of this project was to develop a high-performance sentiment analysis system capable of classifying textual reviews into positive or negative categories. The project evolved from simple manual feature extraction to state-of-the-art architectures, ultimately delivering a production-grade machine learning ensemble and an interactive graphical user interface (GUI).

## 2. Dataset and Resources
The system was built and validated using four primary data sources:
*   **Corpus:** 40,000+ labeled reviews (positive-reviews.txt and negative-reviews.txt).
*   **Lexicons:** Expert-curated lists of sentiment-bearing words (positive-words.txt and negative-words.txt).
*   **Hardware:** Utilized MPS (Metal Performance Shaders) for GPU-accelerated training on Apple Silicon.

## 3. Methodology & Architecture
The project implemented two distinct high-performance paths to ensure the Best Result:

### Path A: Hybrid Classical Machine Learning (ml.py)
To achieve peak performance without the overhead of neural networks, a Hybrid Stacking Ensemble was architected:
1.  **Feature Union Layer:** 
    *   **TF-IDF N-Grams (1,2):** Captured statistical importance and local context.
    *   **Lexicon Density Extractor:** A custom transformer calculated the concentration of sentiment-heavy words.
2.  **Stacking Ensemble Layer:**
    *   **Base Models:** Logistic Regression, LinearSVC (SVM), and Complement Naive Bayes.
    *   **Meta-Model:** A final Logistic Regression judge learned to weigh the predictions of the base models.
3.  **Optimization:** GridSearchCV was employed to fine-tune regularization parameters, resulting in a final accuracy of 94.26%.

### Path B: Deep Learning / Transformers (main.py)
For maximum linguistic nuance, the system utilized Fine-tuned Transformers:
*   **Model:** DistilBERT-base-uncased.
*   **Training:** 3 epochs of fine-tuning with a linear warmup and weight decay.
*   **Performance:** Achieved a state-of-the-art accuracy of 95.76%.

## 4. Performance Results
| Methodology | Accuracy | Key Advantage |
| :--- | :--- | :--- |
| Manual Feature Counting (Baseline) | ~81.4% | Simple, low compute. |
| TF-IDF + Logistic Regression | ~92.7% | Strong statistical baseline. |
| **Hybrid Ensemble + GridSearch (ml.py)** | **94.26%** | **Best Classical ML Result.** |
| **Fine-tuned DistilBERT (main.py)** | **95.76%** | **Highest Overall Accuracy.** |

## 5. Graphical User Interface (GUI)
A professional desktop application was developed (gui_ml.py) using CustomTkinter. It features an analytical console that provides real-time sentiment prediction, confidence ranking, and a visual breakdown of lexicon word matches.

## 6. Limitations & Future Work
While the system achieves high accuracy, future improvements could include:
*   **Explainability**: Integrating SHAP or LIME to explain model decisions visually.
*   **Model Compression**: Exporting the Transformer to ONNX for even faster inference.

---
**Engineering Goal:** Achieved  
**Final Accuracy:** 95.76%
