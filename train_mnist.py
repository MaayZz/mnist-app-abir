"""
Script d'entraînement pour l'optimisation d'exactitude du modèle MNIST - Défi d'optimisation
Ce script entraîne un réseau de neurones convolutifs (CNN) avec régularisation (Dropout, Batch Normalization)
et augmentation de données (data augmentation) pour obtenir plus de 99.2% d'exactitude.
"""

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator

def train_and_save():
    print("⏳ Loading MNIST dataset...")
    mnist = tf.keras.datasets.mnist
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    
    # Prétraitement et normalisation [0, 1]
    x_train = x_train.reshape(-1, 28, 28, 1).astype("float32") / 255.0
    x_test = x_test.reshape(-1, 28, 28, 1).astype("float32") / 255.0
    
    # Encodage One-hot des labels
    y_train = tf.keras.utils.to_categorical(y_train, 10)
    y_test = tf.keras.utils.to_categorical(y_test, 10)
    
    # Générateur pour l'augmentation de données (Data Augmentation)
    # Simule les variations de tracé manuel des utilisateurs (rotation, décalage, zoom)
    datagen = ImageDataGenerator(
        rotation_range=12,
        zoom_range=0.12,
        width_shift_range=0.1,
        height_shift_range=0.1
    )
    datagen.fit(x_train)
    
    # Définition de l'architecture CNN robuste
    print("🧠 Defining CNN architecture...")
    model = models.Sequential([
        # Bloc Convolutif 1
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Bloc Convolutif 2
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Couches de Classification
        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(10, activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("🚀 Training starting (15 epochs)...")
    # Entraînement avec augmentation de données
    model.fit(
        datagen.flow(x_train, y_train, batch_size=64),
        epochs=15,
        validation_data=(x_test, y_test)
    )
    
    # Évaluation sur le jeu de test
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"📊 Accuracy on test set: {test_acc * 100:.2f}%")
    
    # Sauvegarde du modèle
    model.save("mnist_model_improved.h5")
    print("🎉 Saved model successfully as mnist_model_improved.h5!")

if __name__ == "__main__":
    train_and_save()
