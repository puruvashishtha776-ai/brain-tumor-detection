import os
import cv2
import matplotlib.pyplot as plt

# Path to your training folder
train_path = "C:\\Users\\PURU VASHISHTHA\\Desktop\\my project\\archive (1)\\Training"

# Get all categories
categories = os.listdir(train_path)
print("Categories found:", categories)

# Visualize one image from each category
fig, axes = plt.subplots(1, len(categories), figsize=(15, 5))

for i, category in enumerate(categories):
    folder = os.path.join(train_path, category)
    img_name = os.listdir(folder)[0]          # pick first image
    img_path = os.path.join(folder, img_name)
    
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) # fix colors
    
    axes[i].imshow(img)
    axes[i].set_title(category)
    axes[i].axis('off')

plt.suptitle("Sample MRI Images", fontsize=16)
plt.tight_layout()
plt.show()




#preprocessing
import os
import cv2
import numpy as np

train_path = "C:\\Users\\PURU VASHISHTHA\\Desktop\\my project\\archive (1)\\Training"  # your path
test_path  = "C:\\Users\\PURU VASHISHTHA\\Desktop\\my project\\archive (1)\\Testing"   # your path

IMG_SIZE = 128  # resize all images to 128x128

def load_data(data_path):
    images = []
    labels = []
    categories = os.listdir(data_path)
    
    for label, category in enumerate(categories):
        folder = os.path.join(data_path, category)
        for img_name in os.listdir(folder):
            img_path = os.path.join(folder, img_name)
            img = cv2.imread(img_path)
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))  # same size
            img = img / 255.0                            # normalize (0-1)
            images.append(img)
            labels.append(label)
    
    return np.array(images), np.array(labels)

print("Loading training data...")
X_train, y_train = load_data(train_path)

print("Loading testing data...")
X_test, y_test = load_data(test_path)

print(f"Training images shape: {X_train.shape}")
print(f"Testing images shape : {X_test.shape}")
print(f"Training labels      : {y_train.shape}")


#builing CNN model
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

model = Sequential([
    # Block 1 — detect basic features (edges, shapes)
    Conv2D(32, (3,3), activation='relu', input_shape=(128, 128, 3)),
    MaxPooling2D(2, 2),

    # Block 2 — detect complex features
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2, 2),

    # Block 3 — even deeper features
    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2, 2),

    # Flatten & classify
    Flatten(),
    Dense(256, activation='relu'),
    Dropout(0.5),        # prevents overfitting
    Dense(4, activation='softmax')  # 4 classes
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()


#training the model
history = model.fit(
    X_train, y_train,
    epochs=10,
    batch_size=32,
    validation_data=(X_test, y_test)
)



#Plot the accuracy & loss graph.
import matplotlib.pyplot as plt

# Accuracy plot
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

# Loss plot
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.show()



#reducing overfitting
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping

# Data Augmentation — creates flipped/rotated/zoomed versions of training images
datagen = ImageDataGenerator(
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    zoom_range=0.1
)
datagen.fit(X_train)

# Improved model with BatchNormalization
model2 = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(128, 128, 3)),
    BatchNormalization(),
    MaxPooling2D(2, 2),

    Conv2D(64, (3,3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D(2, 2),

    Conv2D(128, (3,3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D(2, 2),

    Flatten(),
    Dense(256, activation='relu'),
    Dropout(0.5),
    Dense(4, activation='softmax')
])

model2.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Early stopping — stops if val_loss doesn't improve for 3 epochs
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True
)

# Train with augmented data
history2 = model2.fit(
    datagen.flow(X_train, y_train, batch_size=32),
    epochs=20,
    validation_data=(X_test, y_test),
    callbacks=[early_stop]
)

# Save the model
model2.save("brain_tumor_model.h5")
print("Model saved!")