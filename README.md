# 🍛 FoodDetect+
**Indian Cuisine: Food Recognition, Nutrition Analysis & Offline GenAI Insights**

FoodVisionAI is an end-to-end AI system that detects Indian food items from images, displays nutritional information with Nutri-Score, and provides intelligent, dish-aware explanations using offline GenAI.

This project combines **Computer Vision**, **Data Analytics**, **Deep Learning**, and **Generative AI** in a single interactive application.

---

## 🚀 Features

- 📷 Image-based food recognition (80 Indian dishes)
- 🧠 Deep learning model using EfficientNet-B0
- 📊 Nutrition facts per 100g (CSV-based lookup)
- 🟢 Nutri-Score (A–E) health indicator
- 🤖 Offline GenAI (Ollama + Phi-3 Mini)
- 🛡️ Confidence threshold to avoid unreliable predictions
- 🎨 Clean and elegant Streamlit UI

---

## 🏗️ Project Architecture
FoodDetect+/
│
├── app/
│ └── streamlit_app.py # Frontend UI
│
├── src/
│ ├── train.py # Model training pipeline
│ ├── evaluate.py # Validation & test evaluation
│ ├── predict.py # Inference utilities
│ ├── nutrition.py # Nutrition DB + Nutri-Score
│ └── genai.py # Offline GenAI logic (Ollama)
│
├── data/
│ ├── raw/ # Original dataset
│ ├── processed/ # Train/val/test splits
│ └── nutrition/
│ └── nutrition.csv # Nutrition + Nutri-Score data
│
├── models/
│ ├── model.pt # Trained model weights
│ └── classes.json # Class labels
│
├── requirements.txt
├── README.md
└── .venv/

---

## 📂 Dataset

- **Indian Food Images Dataset (Kaggle)**
- ~4,000 images
- 80 Indian food categories
- Folder-based class labels

Dataset structure:
dataset/
├── biryani/
├── butter_chicken/
├── dosa/
├── gulab_jamun/
└── ...

---

## 🧪 Data Preprocessing

- Train / Validation / Test split: **80 / 10 / 10**
- Image resizing: **224 × 224**
- Normalization: ImageNet mean & std
- Augmentation:
  - Random horizontal flip
  - Minor rotations

---

## 🧠 Model Details

### Architecture
- **EfficientNet-B0**
- Pretrained on ImageNet
- Classifier head replaced for 80 classes

### Training Strategy
1. **Phase 1** – Train classifier head (backbone frozen)
2. **Phase 2** – Partial fine-tuning of backbone layers

### Hyperparameters
- Optimizer: AdamW
- Loss: Cross Entropy
- Batch size: 32
- Head learning rate: 1e-3
- Fine-tuning learning rate: 5e-5
- Epochs: ~20 total

### Final Performance
- Validation Accuracy: ~72%
- Test Accuracy: ~71%

---

## 🛡️ Prediction Reliability

- A **confidence threshold (≥ 50%)** is applied
- If confidence < threshold:
  - No food prediction
  - No nutrition shown
- Prevents incorrect or misleading nutrition advice

---

## 🥗 Nutrition Database

Nutrition data is stored in a CSV file:

Food_Item, Calories_100g, Protein_g, Total_Fat_g,
Cholesterol_mg, Sodium_mg, Total_Carbohydrates_g, Nutri_Score

### Nutri-Score
- A (Best) → E (Worst)
- Displayed as a color-coded badge
- Helps users quickly assess food healthiness

---

## 🤖 GenAI Integration (Offline)

### Why Offline GenAI?
- No API cost
- No internet dependency
- Reliable during demos and exams
- Privacy-friendly

### Technology
- **Ollama**
- Model: `phi3:mini` (lightweight, fast)

### Capabilities
- Dish explanation
- Nutrition interpretation
- Healthier alternatives
- Meal pairing suggestions
- Context-aware Q&A

Fallback logic is used if Ollama is not installed.

---

## 🎨 User Interface

Built using **Streamlit**:
- Clean, minimal layout
- Image upload & preview
- Food name only (no clutter)
- Nutrition table (2 decimal precision)
- Nutri-Score badge
- GenAI Q&A section

---

## 🖥️ System Requirements

- macOS (Apple Silicon recommended)
- Python ≥ 3.9
- RAM: ≥ 16 GB (24 GB recommended)
- Apple GPU supported via **MPS**

---

## ⚙️ Installation & Setup

### 1️⃣ Create virtual environment
```bash
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies

pip install -r requirements.txt

# Install Ollama (optional but recommended)

brew install ollama
ollama pull phi3:mini
ollama serve

# Train the Model

python src/train.py \
  --data_dir data/processed \
  --out_dir models \
  --img_size 224 \
  --batch 32 \
  --epochs_head 6 \
  --epochs_ft 15 \
  --lr_head 1e-3 \
  --lr_ft 5e-5 \
  --num_workers 0

# Evaluate Model

python src/evaluate.py --model_dir models --data_dir data/processed --split test

# Run the app
streamlit run app/streamlit_app.py
```

### Run the Application

Open browser at: http://localhost:8501

## Future Enhancements

- Portion size estimation
- Multi-food plate detection
- Mobile app deployment
- Personalized diet recommendations
- Cloud deployment (optional)

## Academic Relevance

- This project demonstrates:
- Transfer learning
- Deep learning deployment
- Data integration
- Responsible AI practices
- Generative AI usage
- Full-stack ML application design

## 👨‍🎓 Author

Gautam Chugh
MSc Applied Data Science & Analytics
SRH University, Germany

## 📜 License

This project is for academic and educational purposes.