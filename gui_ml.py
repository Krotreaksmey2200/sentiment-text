import os
import re
import joblib
import numpy as np
import customtkinter as ctk
from ml import LexiconFeatureExtractor # Crucial for loading the model

# UI Configuration
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

class AdvancedMLConsole(ctk.CTk):
    def __init__(self):
        super().__init__()

        # Paths
        self.model_path = "best_hybrid_ensemble.pkl"
        
        # Configure Window
        self.title("AI Sentiment Intelligence Console")
        self.geometry("900x700")
        
        # Main Grid Layout
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)

        # 1. Header & Benchmark Badge
        self.header_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.header_frame.grid(row=0, column=0, padx=20, pady=(20, 10), sticky="ew")
        self.header_frame.grid_columnconfigure(0, weight=1)

        self.title_label = ctk.CTkLabel(
            self.header_frame, 
            text="SENTIMENT INTELLIGENCE CONSOLE", 
            font=ctk.CTkFont(size=24, weight="bold", family="Monospace")
        )
        self.title_label.grid(row=0, column=0, sticky="w")

        self.badge = ctk.CTkLabel(
            self.header_frame, 
            text="MODEL ACCURACY: 94.26%", 
            font=ctk.CTkFont(size=12, weight="bold"),
            fg_color="#1F538D",
            corner_radius=8,
            padx=10
        )
        self.badge.grid(row=0, column=1, sticky="e")

        # 2. Input Panel
        self.input_label = ctk.CTkLabel(self, text="ANALYTICAL INPUT", font=ctk.CTkFont(size=12, weight="bold"))
        self.input_label.grid(row=1, column=0, padx=40, pady=(10, 0), sticky="w")
        
        self.input_text = ctk.CTkTextbox(self, height=150, font=ctk.CTkFont(size=14))
        self.input_text.grid(row=2, column=0, padx=40, pady=10, sticky="nsew")
        self.input_text.insert("0.0", "Paste review for deep analysis...")

        # 3. Action Buttons
        self.action_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.action_frame.grid(row=3, column=0, padx=40, pady=10, sticky="ew")
        self.action_frame.grid_columnconfigure((0, 1), weight=1)

        self.analyze_btn = ctk.CTkButton(
            self.action_frame, 
            text="EXECUTE ANALYSIS", 
            command=self.execute_analysis,
            height=45,
            font=ctk.CTkFont(weight="bold")
        )
        self.analyze_btn.grid(row=0, column=0, padx=(0, 10), sticky="ew")

        self.clear_btn = ctk.CTkButton(
            self.action_frame, 
            text="RESET CONSOLE", 
            command=self.reset_console,
            height=45,
            fg_color="#333333",
            hover_color="#444444"
        )
        self.clear_btn.grid(row=0, column=1, padx=(10, 0), sticky="ew")

        # 4. Results & Insights Dashboard
        self.dashboard = ctk.CTkFrame(self, corner_radius=15)
        self.dashboard.grid(row=4, column=0, padx=40, pady=(10, 30), sticky="ew")
        self.dashboard.grid_columnconfigure((0, 1, 2), weight=1)

        # Result Column
        self.res_box = self.create_insight_box(self.dashboard, "SENTIMENT RESULT", 0)
        self.res_val = ctk.CTkLabel(self.res_box, text="IDLE", font=ctk.CTkFont(size=28, weight="bold"))
        self.res_val.pack(pady=20)

        # Lexicon Column
        self.lex_box = self.create_insight_box(self.dashboard, "LEXICON MATCHES", 1)
        self.pos_match = ctk.CTkLabel(self.lex_box, text="Positive: 0", text_color="#27AE60")
        self.pos_match.pack()
        self.neg_match = ctk.CTkLabel(self.lex_box, text="Negative: 0", text_color="#C0392B")
        self.neg_match.pack(pady=(0, 10))

        # Rank Column
        self.rank_box = self.create_insight_box(self.dashboard, "CONFIDENCE RANK", 2)
        self.rank_val = ctk.CTkLabel(self.rank_box, text="N/A", font=ctk.CTkFont(size=22, weight="bold"))
        self.rank_val.pack(pady=5)
        self.prob_bar = ctk.CTkProgressBar(self.rank_box)
        self.prob_bar.pack(padx=20, pady=10)
        self.prob_bar.set(0)

        self.load_engine()

    def create_insight_box(self, parent, title, col):
        box = ctk.CTkFrame(parent, fg_color="#222222", corner_radius=10)
        box.grid(row=0, column=col, padx=10, pady=15, sticky="nsew")
        label = ctk.CTkLabel(box, text=title, font=ctk.CTkFont(size=11, weight="bold"), text_color="gray")
        label.pack(pady=(10, 5))
        return box

    def load_engine(self):
        if not os.path.exists(self.model_path):
            self.res_val.configure(text="ERROR: NO MODEL", text_color="red")
            return
        self.pipeline = joblib.load(self.model_path)
        # Extract the lexicon extractor from the pipeline to access its sets
        self.lexicon_extractor = self.pipeline.named_steps['features'].transformer_list[1][1]

    def execute_analysis(self):
        text = self.input_text.get("0.0", "end").strip()
        if not text or text == "Paste review for deep analysis...": return

        # 1. Pipeline Prediction
        prediction = self.pipeline.predict([text])[0]
        probs = self.pipeline.predict_proba([text])[0]
        confidence = np.max(probs)

        # 2. Manual Lexicon Feature Analysis (for "All Feature" requirement)
        words = re.sub(r"[^a-zA-Z ]", "", text.lower()).split()
        p_count = sum(1 for w in words if w in self.lexicon_extractor.pos_set)
        n_count = sum(1 for w in words if w in self.lexicon_extractor.neg_set)

        # 3. Update Results
        if prediction == 1:
            self.res_val.configure(text="POSITIVE", text_color="#2ECC71")
        else:
            self.res_val.configure(text="NEGATIVE", text_color="#E74C3C")

        # 4. Update Lexicons
        self.pos_match.configure(text=f"Positive Words: {p_count}")
        self.neg_match.configure(text=f"Negative Words: {n_count}")

        # 5. Update Rank & Probability
        if confidence > 0.85: rank = "HIGH CERTAINTY"
        elif confidence > 0.65: rank = "MEDIUM"
        else: rank = "LOW"
        
        self.rank_val.configure(text=rank, text_color="#3498DB")
        self.prob_bar.set(confidence)

    def reset_console(self):
        self.input_text.delete("0.0", "end")
        self.res_val.configure(text="IDLE", text_color="white")
        self.pos_match.configure(text="Positive: 0")
        self.neg_match.configure(text="Negative: 0")
        self.rank_val.configure(text="N/A", text_color="white")
        self.prob_bar.set(0)

if __name__ == "__main__":
    app = AdvancedMLConsole()
    app.mainloop()
