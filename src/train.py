import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, Model
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support

def build_model(input_shape=(224, 224, 3)):
    # Data Augmentation sequential block
    data_augmentation = tf.keras.Sequential([
        layers.RandomRotation(0.15),
        layers.RandomZoom(0.15),
        layers.RandomFlip("horizontal"),
        layers.Rescaling(1./127.5, offset=-1.0) # Preprocessing for MobileNetV2: [-1, 1]
    ], name="data_augmentation")

    # Load pretrained MobileNetV2 base model
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights='imagenet'
    )
    
    # Freeze the pretrained base model weights
    base_model.trainable = False
    
    # Define model architecture
    inputs = layers.Input(shape=input_shape)
    x = data_augmentation(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(1, activation='sigmoid')(x) # Binary classification output
    
    model = Model(inputs, outputs, name="cats_vs_dogs_classifier")
    return model

def main():
    print("TensorFlow Version:", tf.__version__)
    
    # GPU check
    gpus = tf.config.list_physical_devices('GPU')
    print("Num GPUs Available: ", len(gpus))
    
    # Set paths
    train_dir = "data/processed/train"
    val_dir = "data/processed/val"
    test_dir = "data/processed/test"
    plots_dir = "plots"
    os.makedirs(plots_dir, exist_ok=True)
    
    image_size = (224, 224)
    batch_size = 32
    
    # Load datasets
    print("Loading datasets...")
    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        image_size=image_size,
        batch_size=batch_size,
        label_mode='binary'
    )
    
    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        image_size=image_size,
        batch_size=batch_size,
        label_mode='binary'
    )
    
    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        image_size=image_size,
        batch_size=batch_size,
        label_mode='binary',
        shuffle=False
    )
    
    # Prefetch for performance
    train_ds = train_ds.prefetch(buffer_size=tf.data.AUTOTUNE)
    val_ds = val_ds.prefetch(buffer_size=tf.data.AUTOTUNE)
    test_ds = test_ds.prefetch(buffer_size=tf.data.AUTOTUNE)
    
    # Build and compile model
    model = build_model()
    model.summary()
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    # Train model
    epochs = 10
    print(f"Starting training for {epochs} epochs...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs
    )
    
    # Save model as model.h5
    model_path = "model.h5"
    print(f"Saving trained model to {model_path}...")
    model.save(model_path)
    
    # Generate and save separate plots
    print("Generating training plots...")
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    epochs_range = range(1, epochs + 1)
    
    # Plot 1: Accuracy Curve
    plt.figure(figsize=(8, 6))
    plt.plot(epochs_range, acc, 'b-o', label='Training Accuracy')
    plt.plot(epochs_range, val_acc, 'r-s', label='Validation Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend(loc='lower right')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.savefig(os.path.join(plots_dir, 'accuracy_curve.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot 2: Loss Curve
    plt.figure(figsize=(8, 6))
    plt.plot(epochs_range, loss, 'b-o', label='Training Loss')
    plt.plot(epochs_range, val_loss, 'r-s', label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend(loc='upper right')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.savefig(os.path.join(plots_dir, 'loss_curve.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Evaluate on test set
    print("Evaluating on test dataset...")
    test_loss, test_acc = model.evaluate(test_ds)
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}")
    
    # Extract labels and make predictions for precision/recall/f1-score and confusion matrix
    y_true = []
    y_pred = []
    test_images_list = []
    
    # Save a batch of test images for visualization
    for images, labels in test_ds:
        preds = model.predict(images)
        y_true.extend(labels.numpy().flatten())
        y_pred.extend(preds.flatten())
        
        # Keep track of some images for sample predictions plot
        if len(test_images_list) < 10:
            test_images_list.extend(images.numpy())
            
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_pred_binary = (y_pred >= 0.5).astype(int)
    
    # Calculate precision, recall, F1
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred_binary, average='binary')
    print("\n--- Evaluation Metrics ---")
    print(f"Accuracy:  {test_acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    
    # Write evaluation results to a file for report reference
    with open("evaluation_metrics.txt", "w") as f:
        f.write("--- Cats vs Dogs Classifier Evaluation Metrics ---\n")
        f.write(f"Test Accuracy:  {test_acc:.4f}\n")
        f.write(f"Test Precision: {precision:.4f}\n")
        f.write(f"Test Recall:    {recall:.4f}\n")
        f.write(f"Test F1-Score:  {f1:.4f}\n")
        f.write("\nClassification Report:\n")
        f.write(classification_report(y_true, y_pred_binary, target_names=['Cat', 'Dog']))
        
    # Plot 3: Confusion Matrix
    print("Plotting confusion matrix...")
    cm = confusion_matrix(y_true, y_pred_binary)
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.colorbar()
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ['Cat', 'Dog'])
    plt.yticks(tick_marks, ['Cat', 'Dog'])
    
    # Text annotation in the confusion matrix
    thresh = cm.max() / 2.
    for i, j in np.ndindex(cm.shape):
        plt.text(j, i, format(cm[i, j], 'd'),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")
                 
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'confusion_matrix.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot 4: Sample Predictions (5 images)
    print("Generating sample predictions visualization...")
    plt.figure(figsize=(15, 6))
    
    # We will pick 5 images to visualize (e.g. index 0, 10, 20, 30, 40)
    indices = [0, 10, 20, 30, 40]
    # Adjust in case we have fewer images (unlikely)
    indices = [idx for idx in indices if idx < len(test_images_list)]
    
    for i, idx in enumerate(indices[:5]):
        img = test_images_list[idx]
        actual = int(y_true[idx])
        pred_prob = y_pred[idx]
        pred_label = int(pred_prob >= 0.5)
        
        # Format labels
        actual_name = "Dog" if actual == 1 else "Cat"
        pred_name = "Dog" if pred_label == 1 else "Cat"
        conf = pred_prob if pred_label == 1 else (1.0 - pred_prob)
        conf_pct = conf * 100.0
        
        # Display raw image (image_dataset_from_directory returns float32 in 0-255 range, let's cast to uint8 for imshow)
        img_display = img.astype(np.uint8)
        
        plt.subplot(1, 5, i + 1)
        plt.imshow(img_display)
        plt.axis('off')
        
        # Colors: Green if correct, Red if incorrect
        color = 'green' if actual == pred_label else 'red'
        
        plt.title(
            f"Image {i+1}\nActual: {actual_name}\nPredicted: {pred_name}\nConf: {conf_pct:.1f}%",
            color=color,
            fontsize=10
        )
        
        # Print textual info for log
        print(f"Sample {i+1}: Actual={actual_name}, Predicted={pred_name}, Conf={conf_pct:.1f}%")
        
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'sample_predictions.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("Sample predictions plot saved successfully.")

if __name__ == "__main__":
    main()
