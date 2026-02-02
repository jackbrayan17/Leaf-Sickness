import streamlit as st
import tensorflow as tf
import builtins
builtins.tf = tf
from PIL import Image
import numpy as np
import json
import os

# Configuration de la page
st.set_page_config(
    page_title="RiceGuard - Détection des Maladies du Riz",
    page_icon="🌾",
    layout="centered"
)

# Masquer les menus Streamlit par défaut pour un look plus "pro"
hide_st_style = """
            <style>
            #MainMenu {visibility: hidden;}
            footer {visibility: hidden;}
            header {visibility: hidden;}
            </style>
            """
st.markdown(hide_st_style, unsafe_allow_html=True)

# Chargement des ressources
@st.cache_resource
def load_model_and_classes():
    model = tf.keras.models.load_model(
        'fixed_rice_model.keras',
        compile=False, # Souvent utile pour éviter les erreurs d'optimiseur
        safe_mode=False
    )
    with open('class_names.json', 'r') as f:
        class_names = json.load(f)
    return model, class_names
    with open('class_names.json', 'r') as f:
        class_names = json.load(f)
    return model, class_names
 
def preprocess_image(image):
    image = image.resize((224, 224))
    img_array = tf.keras.preprocessing.image.img_to_array(image)
    img_array = np.expand_dims(img_array, axis=0)
    # Note: Le preprocessing MobileNetV2 est inclus dans le modèle via une couche Lambda
    return img_array

# --- Interface ---
st.title("🌾 RiceGuard AI")
st.markdown("""
Bienvenue sur **RiceGuard**. Cette application utilise un réseau de neurones convolutif (CNN) 
pour identifier les maladies des feuilles de riz à partir d'une simple photo.
""")

# Vérifier si le modèle existe
if not os.path.exists('best_rice_model.keras'):
    st.warning("🔄 Le modèle est en cours de préparation ou introuvable. Veuillez patienter.")
    st.info("Si vous êtes le développeur, lancez `python train_rice.py` pour générer le modèle.")
    st.stop()

try:
    model, class_names = load_model_and_classes()
except Exception as e:
    st.error(f"Erreur lors du chargement du modèle : {e}")
    st.stop()

uploaded_file = st.file_uploader("Téléchargez une image de feuille de riz (JPG, PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    
    st.write("---")
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.image(image, caption="Image analysée", use_container_width=True)
    
    with col2:
        st.subheader("Résultat du Diagnostic")
        
        with st.spinner('Analyse de l\'image...'):
            # Prédiction
            processed_img = preprocess_image(image)
            predictions = model.predict(processed_img, verbose=0)
            
            idx = np.argmax(predictions[0])
            predicted_class = class_names[idx]
            confidence = 100 * predictions[0][idx]
            
            if "healthy" in predicted_class.lower():
                st.success(f"**État : {predicted_class.upper()}**")
            else:
                st.error(f"**Diagnostic : {predicted_class.upper()}**")
                
            st.write(f"**Indice de confiance :** {confidence:.2f}%")
            st.progress(int(confidence))

    st.write("---")
    st.subheader("Détails des probabilités")
    
    # Affichage sous forme de barres
    for i, class_name in enumerate(class_names):
        prob = predictions[0][i] * 100
        st.write(f"{class_name} : {prob:.1f}%")
        st.progress(int(prob))

else:
    st.info("💡 **Conseil :** Pour une meilleure précision, assurez-vous que la feuille est bien centrée et que les symptômes sont visibles.")

# Footer
st.sidebar.markdown("---")
st.sidebar.title("À propos")
st.sidebar.info(
    "RiceGuard utilise un modèle CNN basé sur MobileNetV2, "
    "entraîné sur des milliers d'images de feuilles de riz."
)
st.sidebar.text("Version 1.0.0")
