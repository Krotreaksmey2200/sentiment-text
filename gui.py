import os
import torch
import customtkinter as ctk
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Set the appearance and theme
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

class SentimentAIApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        # Model Path
        self.model_path = "./best_sentiment_model"
        
        # Configure Window
        self.title("Sentiment AI Analyzer")
        self.geometry("700x550")
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(3, weight=1)

        # 1. Header
        self.header_label = ctk.CTkLabel(
            self, 
            text="Sentiment AI Analyzer", 
            font=ctk.CTkFont(size=28, weight="bold")
        )
        self.header_label.grid(row=0, column=0, padx=20, pady=(30, 10))

        self.subheader_label = ctk.CTkLabel(
            self, 
            text="Powered by Fine-tuned DistilBERT", 
            font=ctk.CTkFont(size=14),
            text_color="gray"
        )
        self.subheader_label.grid(row=1, column=0, padx=20, pady=(0, 20))

        # 2. Input Section
        self.input_text = ctk.CTkTextbox(self, height=150, font=ctk.CTkFont(size=14))
        self.input_text.grid(row=2, column=0, padx=40, pady=10, sticky="ew")
        self.input_text.insert("0.0", "Enter your review here...")

        # 3. Control Section
        self.button_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.button_frame.grid(row=3, column=0, padx=40, pady=20, sticky="ew")
        self.button_frame.grid_columnconfigure((0, 1), weight=1)

        self.analyze_button = ctk.CTkButton(
            self.button_frame, 
            text="Analyze Sentiment", 
            command=self.analyze_sentiment,
            font=ctk.CTkFont(size=16, weight="bold"),
            height=45
        )
        self.analyze_button.grid(row=0, column=0, padx=10, pady=10, sticky="ew")

        self.clear_button = ctk.CTkButton(
            self.button_frame, 
            text="Clear Input", 
            command=self.clear_input,
            fg_color="transparent",
            border_width=2,
            height=45
        )
        self.clear_button.grid(row=0, column=1, padx=10, pady=10, sticky="ew")

        # 4. Result Section (The Result Card)
        self.result_card = ctk.CTkFrame(self, height=120, corner_radius=15)
        self.result_card.grid(row=4, column=0, padx=40, pady=(10, 40), sticky="ew")
        self.result_card.grid_propagate(False)
        self.result_card.grid_columnconfigure(0, weight=1)
        self.result_card.grid_rowconfigure((0, 1), weight=1)

        self.result_label = ctk.CTkLabel(
            self.result_card, 
            text="Result will appear here", 
            font=ctk.CTkFont(size=22, weight="bold")
        )
        self.result_label.grid(row=0, column=0, pady=(15, 0))

        self.confidence_label = ctk.CTkLabel(
            self.result_card, 
            text="", 
            font=ctk.CTkFont(size=14)
        )
        self.confidence_label.grid(row=1, column=0, pady=(0, 15))

        # Initializing the model
        self.load_model()

    def load_model(self):
        self.result_label.configure(text="Loading Model...")
        self.update()

        if not os.path.exists(self.model_path):
            self.result_label.configure(text="Error: Model not found", text_color="#E74C3C")
            self.analyze_button.configure(state="disabled")
            return

        try:
            # Device setup
            self.device = "cpu"
            if torch.backends.mps.is_available(): self.device = "mps"
            elif torch.cuda.is_available(): self.device = "cuda"

            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_path).to(self.device)
            self.result_label.configure(text="AI Model Ready", text_color="#3498DB")
        except Exception as e:
            self.result_label.configure(text=f"Error loading model: {str(e)[:30]}...", text_color="#E74C3C")

    def analyze_sentiment(self):
        text = self.input_text.get("0.0", "end").strip()
        if not text or text == "Enter your review here...":
            return

        self.result_label.configure(text="Analyzing...", text_color="white")
        self.result_card.configure(fg_color="#2B2B2B") # Reset to neutral
        self.update()

        # Tokenize and predict
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
            prediction = torch.argmax(probs, dim=-1).item()
            confidence = probs[0][prediction].item()

        if prediction == 1:
            sentiment = "POSITIVE"
            color = "#27AE60" # Professional Green
        else:
            sentiment = "NEGATIVE"
            color = "#C0392B" # Professional Red

        # Update UI
        self.result_label.configure(text=sentiment, text_color="white")
        self.confidence_label.configure(text=f"Confidence Score: {confidence:.2%}")
        self.result_card.configure(fg_color=color)

    def clear_input(self):
        self.input_text.delete("0.0", "end")
        self.result_label.configure(text="Result will appear here", text_color="white")
        self.confidence_label.configure(text="")
        self.result_card.configure(fg_color="#2B2B2B")

if __name__ == "__main__":
    app = SentimentAIApp()
    app.mainloop()
