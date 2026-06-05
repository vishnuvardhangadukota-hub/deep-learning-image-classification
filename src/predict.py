import sys
import os
import tensorflow as tf
import numpy as np

def predict_image(image_path, model_path="model.h5"):
    # Check if files exist
    if not os.path.exists(image_path):
        print(f"Error: Image file '{image_path}' not found.")
        sys.exit(1)
        
    if not os.path.exists(model_path):
        print(f"Error: Model file '{model_path}' not found. Please train the model first.")
        sys.exit(1)
        
    print(f"Loading model from {model_path}...")
    model = tf.keras.models.load_model(model_path)
    
    print(f"Preprocessing image {image_path}...")
    # Load and resize image
    img = tf.keras.utils.load_img(
        image_path,
        target_size=(224, 224)
    )
    img_array = tf.keras.utils.img_to_array(img)
    img_array = tf.expand_dims(img_array, 0) # Create batch axis (1, 224, 224, 3)
    
    print("Running classification...")
    # Since Rescaling is built into the model's data_augmentation block,
    # we can pass the raw [0, 255] float image array directly.
    predictions = model.predict(img_array)
    score = predictions[0][0]
    
    # Class mapping: Cat (0), Dog (1)
    if score >= 0.5:
        class_name = "Dog"
        confidence = score
    else:
        class_name = "Cat"
        confidence = 1.0 - score
        
    confidence_pct = confidence * 100.0
    print("\n" + "="*40)
    print(f"Prediction: {class_name}")
    print(f"Confidence: {confidence_pct:.2f}%")
    print("="*40)
    
    return class_name, confidence_pct

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/predict.py <path_to_image> [path_to_model]")
        sys.exit(1)
        
    img_path = sys.argv[1]
    model_path = sys.argv[2] if len(sys.argv) > 2 else "model.h5"
    
    predict_image(img_path, model_path)
