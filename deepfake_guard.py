"""Deepfake-Guard
Simplified deepfake detection pipeline using a CNN classifier.
NOTE: This is a template with a small example model. For real-world performance, replace model and dataset.
"""
import os
import numpy as np

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
    from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array, load_img
except Exception as e:
    tf = None

MODEL_PATH = 'deepfake_model.h5'

def build_simple_cnn(input_shape=(64,64,3)):
    model = Sequential([
        Conv2D(32, (3,3), activation='relu', input_shape=input_shape),
        MaxPooling2D((2,2)),
        Conv2D(64, (3,3), activation='relu'),
        MaxPooling2D((2,2)),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

def train_sample_model(data_dir='dataset', epochs=5, batch_size=8):
    if tf is None:
        raise RuntimeError('TensorFlow is required to train the model.')
    # Using ImageDataGenerator assumes dataset has 'real' and 'fake' subfolders
    train_datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)
    train_gen = train_datagen.flow_from_directory(
        data_dir,
        target_size=(64,64),
        batch_size=batch_size,
        class_mode='binary',
        subset='training'
    )
    val_gen = train_datagen.flow_from_directory(
        data_dir,
        target_size=(64,64),
        batch_size=batch_size,
        class_mode='binary',
        subset='validation'
    )
    model = build_simple_cnn(input_shape=(64,64,3))
    model.fit(train_gen, epochs=epochs, validation_data=val_gen)
    model.save(MODEL_PATH)
    print(f'Model saved to {MODEL_PATH}')

def predict_image(image_path, model_path=MODEL_PATH):
    if tf is None:
        raise RuntimeError('TensorFlow is required for prediction.')
    if not os.path.exists(model_path):
        raise FileNotFoundError('Model file not found. Train first.')
    model = tf.keras.models.load_model(model_path)
    img = load_img(image_path, target_size=(64,64))
    arr = img_to_array(img) / 255.0
    arr = np.expand_dims(arr, axis=0)
    pred = model.predict(arr)[0][0]
    label = 'fake' if pred > 0.5 else 'real'
    print(f'Prediction: {label} (score={pred:.4f})')
    return label, pred

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Deepfake-Guard: train or predict')
    parser.add_argument('--train', action='store_true', help='Train model using dataset directory with subfolders real/ and fake/')
    parser.add_argument('--predict', type=str, help='Predict image path')
    parser.add_argument('--epochs', type=int, default=5)
    args = parser.parse_args()

    if args.train:
        train_sample_model(epochs=args.epochs)
    elif args.predict:
        predict_image(args.predict)
    else:
        print('Use --train to train or --predict <image_path> to predict.')