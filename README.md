# 🧬 EXPLAINABLE MALARIA DETECTION SYSTEM  
## 🚀 EfficientNetB3 • XAI • Streamlit • Human-Centric AI

A fully automated, futuristic, AI-driven malaria detection pipeline integrating **Deep Learning**, 
**Explainable AI**, and **Agentic Diagnostics** — designed for scalable, interpretable, and 
clinician-ready medical decision support.

---

# 🌍 Project Summary

This project presents a **Human-Centric Explainable AI System for Automated Malaria Detection**, combining:

- **EfficientNet-B3** deep learning  
- **XAI techniques** (Saliency Maps + SmoothGrad)  
- **Agentic LLM-based medical reporting**  
- **Streamlit real-time inference UI**

It identifies **Parasitized vs Uninfected** blood smear cells and provides pixel-level transparency, medical-grade interpretability, and automated clinical summaries.

---

# 🔥 Key Innovations

### 1️⃣ EfficientNetB3-Based Malaria Classifier
- Optimized for medical imaging  
- Trained on ~27,558 images  
- Augmentation + normalization  
- High accuracy & low inference cost  

### 2️⃣ Explainable AI (XAI)
- Saliency Maps  
- SmoothGrad  
- Heatmap overlays  

### 3️⃣ Agentic LLM Diagnostic Engine
Uses environment variables for secure API handling:
```
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
```

### 4️⃣ Fully Automated Streamlit Interface
Upload → Predict → Explain → Download Results  

---

# 🧬 System Pipeline

```
Image Input 
→ EfficientNetB3 Prediction 
→ XAI Generation 
→ Agentic LLM Diagnostic Layer 
→ Final Medical Report
```

---

# 🗂️ Project Structure

```
Explainable_Malaria_Detection/
│── app.py
│── disease_classification.ipynb
│── Explainable_Malaria_detection_final.pdf
│── README.md
│── requirements.txt
│── sample_images/
└── model/ (store via Releases)
```

---

# 🧠 Model Architecture — EfficientNetB3

- Compound scaling  
- GAP → Dense → Dropout → Sigmoid  
- Adam 1e-4  
- EarlyStopping + LR scheduler  

---

# 🎨 Explainable AI (XAI)

### Saliency Maps
### SmoothGrad  
### Heatmaps & overlays  
Clear, clinician-aligned explanations.

---

# 🤖 Agentic Diagnostics (LLM)

Generates:
- medical summary  
- reasoning  
- confidence evaluation  
- next-step suggestions  

---

# 🎛️ Streamlit App

Run:
```
pip install -r requirements.txt
streamlit run app.py
```

---

# 📦 Installation

```
git clone https://github.com/YOUR_USERNAME/Explainable_Malaria_Detection.git
cd Explainable_Malaria_Detection
pip install -r requirements.txt
streamlit run app.py
```

---

# 📁 Model File Handling

Store `.keras` model via:
- GitHub Releases (recommended)  
- OR Git LFS  

---

# 📌 Data Source

**TFDS Malaria Dataset**  
~27k RBC images, two classes.

---

# 📊 Future Enhancements

- ViT models  
- Multi-stage diagnosis  
- Federated learning  
- TF Lite deployment  

---

# 📄 Citation

```
R. Kumar, “Explainable Malaria Detection Using EfficientNetB3 and XAI:
A Human-Centric Diagnostic Approach”, 2025.
```

---

## 🚀 Built for the future of intelligent, transparent, and human-centric medical AI.
