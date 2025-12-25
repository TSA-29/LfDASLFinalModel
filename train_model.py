import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# Load the dataset
df = pd.read_csv('keypoint.csv')

# Separate features (X) and labels (y)
X = df.iloc[:, 1:].values  # All columns except the first (label)
y = df.iloc[:, 0].values   # First column (label)

# Split the data into training and testing sets (75% train, 25% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# Determine the number of unique classes
num_classes = len(np.unique(y))

# Build the MLP model
model = Sequential([
    Dense(20, activation='relu', input_shape=(42,)),
    Dropout(0.5),
    Dense(10, activation='relu'),
    Dense(num_classes, activation='softmax')
])

# Compile the model
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# Set up EarlyStopping
early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, start_from_epoch=300)

# Train the model
history = model.fit(X_train, y_train,
                    epochs=500,
                    batch_size=32,
                    validation_split=0.2,
                    callbacks=[early_stopping])

# Evaluate the model on the test set
y_pred = np.argmax(model.predict(X_test), axis=1)

# Print classification report and accuracy score
print('Classification Report:')
print(classification_report(y_test, y_pred))
print(f'Accuracy Score: {accuracy_score(y_test, y_pred):.4f}')

# Save the trained model
model.save('keypoint_classifier.keras')
print('Model saved as keypoint_classifier.keras')