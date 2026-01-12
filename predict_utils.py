from tensorflow.keras.preprocessing import image
import numpy as np

def predict_image(model, image_path, class_indices, target_size=(128, 128)):
    """
    Predict disease class from an image using the trained model.
    
    Args:
        model: Trained Keras/TensorFlow model
        image_path: Path to the image file
        class_indices: Dictionary mapping class names to indices
        target_size: Target image size for model (default: 128x128)
    
    Returns:
        Tuple of (predicted_class_name, confidence_probability)
    """
    # Load and preprocess image
    img = image.load_img(image_path, target_size=target_size)
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Get predictions from model
    predictions = model.predict(img_array, verbose=0)
    predicted_index = np.argmax(predictions[0])
    confidence = float(predictions[0][predicted_index])

    # Map index back to class name
    class_labels = {v: k for k, v in class_indices.items()}
    predicted_class = class_labels[predicted_index]
    
    # Convert confidence to percentage (0.0 - 100.0)
    confidence_percentage = float(confidence) * 100.0
    return predicted_class, confidence_percentage
