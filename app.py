import streamlit as st
import pandas as pd
import torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
from PIL import Image


import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

import os
import gdown
import streamlit as st

# --- DOWNLOAD MODEL FROM GOOGLE DRIVE ---
@st.cache_resource
def download_model_if_missing():
    model_path = "models/dietmate_vision_weights.pth"
    
    # Check if the model already exists so it doesn't download every time
    if not os.path.exists(model_path):
        st.info("Downloading DietMate AI Vision Model... this takes about 10 seconds.")
        os.makedirs("models", exist_ok=True)
        
        # PASTE YOUR GOOGLE DRIVE FILE ID HERE:
        file_id = "1Oto9knPSlmNyEnnwwFSkRfpC1YUuuWGd" 
        
        url = f'https://drive.google.com/uc?id={file_id}'
        gdown.download(url, model_path, quiet=False)
        st.success("Model downloaded successfully!")

# Trigger the download before loading the vision model
download_model_if_missing()
 

st.title("DietMate AI")

# --- 1. Load Data ---
@st.cache_data
def load_data():
    try:
        return pd.read_excel("data/Anuvaad_INDB_2024.11.xlsx")
    except FileNotFoundError:
        st.error("Database not found!")
        return pd.DataFrame()

food_db = load_data()

# --- 2. Load CUSTOM Faster R-CNN Model ---
@st.cache_resource
def load_custom_vision_model():
    # 20 foods + 1 background = 21 classes
    num_classes = 21
    
    # Load the base model architecture
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT")
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    
    # Load your custom trained weights (Make sure it's in the 'models' folder!)
    # map_location='cpu' ensures it runs smoothly on Streamlit without needing the GPU continuously
    model.load_state_dict(torch.load("models/dietmate_vision_weights.pth", map_location=torch.device('cpu')))
    model.eval()
    return model

cv_model = load_custom_vision_model()

# The exact 20 categories from the Joseph Vettom Kaggle Dataset
custom_categories = {
    1: "Chicken_Curry", 2: "Plain_Omelette", 3: "Spinach_Paneer", 
    4: "Appam", 5: "Avial", 6: "Banana_Chips", 7: "Chapati_Roti", 
    8: "Chocolate_Cake", 9: "Fruit_Salad", 10: "Idli", 11: "Kulfi", 
    12: "Marble_Cake", 13: "Masala_Dosa", 14: "Masala_Vada", 
    15: "Mutton_Biryani", 16: "Pancake", 17: "Sambar", 
    18: "Uttapam", 19: "Lemonade", 20: "Rice_Puttu"
}
# --- Sidebar ---
st.sidebar.header("User Profile")
goal = st.sidebar.selectbox("Goal", ["Weight Loss", "Muscle Gain", "Diabetes Management", "Heart Health"])

# --- Main Interface ---
st.subheader("1. Analyze Your Meal")
uploaded_file = st.file_uploader("Upload a photo of your meal", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Meal", width=400)
    
    with st.spinner("DietMate Vision is analyzing the image..."):
        # Preprocess the image into a PyTorch Tensor
        transform = torchvision.transforms.ToTensor()
        image_tensor = transform(image).unsqueeze(0) # Add a batch dimension
        
        # Run Custom Faster R-CNN prediction
        with torch.no_grad():
            prediction = cv_model(image_tensor)[0]
        
        # Extract the highest confidence detection
        if len(prediction['labels']) > 0:
            best_idx = prediction['scores'].argmax()
            confidence = prediction['scores'][best_idx].item()
            predicted_class_idx = prediction['labels'][best_idx].item()
            
            # Map the predicted ID to the food name
            detected_food_raw = custom_categories.get(predicted_class_idx, "Unknown Food")
            
            # Clean up the name (e.g., "Masala_Dosa" -> "Masala Dosa")
            detected_food = detected_food_raw.replace("_", " ")
            
            st.success(f"Food Detected: **{detected_food}** (Confidence: {confidence:.2f})")
            
            # Look up the detected food in the Anuvaad database
            matches = food_db[food_db['food_name'].str.contains(detected_food, case=False, na=False)]
            
            if not matches.empty:
                # Sort by name length to get the most basic/exact ingredient first
                best_match = matches.assign(name_length=matches['food_name'].str.len()).sort_values('name_length').iloc[0]
                
                st.write("---")
                st.write(f"### Exact Database Match: {best_match['food_name']}")
                
                col1, col2, col3 = st.columns(3)
                col1.metric("🔥 Calories", f"{best_match['energy_kcal']:.1f} kcal")
                col2.metric("🍗 Protein", f"{best_match['protein_g']:.1f} g")
                col3.metric("🍞 Carbs", f"{best_match['carb_g']:.1f} g")
            else:
                st.warning(f"'{detected_food}' recognized by vision model, but not found in the Anuvaad database.")
        else:
             st.warning("No clear food items detected in the image. Try a clearer photo!")

             
# --- Recommendation Engine ---
st.subheader(f"2. Recommendations for {goal}")
if st.button("Show Available Meal Options"):
    if goal == "Muscle Gain":
        recs = food_db.sort_values(by="protein_g", ascending=False).head(5)
        st.write("Here are the best high-protein options available:")
    elif goal == "Weight Loss":
        recs = food_db.sort_values(by="energy_kcal", ascending=True).head(5)
        st.write("Here are the best low-calorie options available:")
    else:
        recs = food_db.head(5)
        
    st.dataframe(recs[['food_name', 'energy_kcal', 'protein_g', 'carb_g']])