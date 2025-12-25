# Sign Language Recognition Project

This project uses MediaPipe hand detection and a neural network to recognize sign language letters in real-time.

## Project Overview

The system consists of three main components:
1. **Data Collection Tool** (`collect_data.py`) - Captures hand landmark data using your webcam
2. **Model Training Tool** (`train_model.py`) - Trains a neural network on the collected data
3. **Real-time Recognition App** (`app.py`) - Uses the trained model to recognize signs in real-time

## Mandatory Files

- `collect_data.py` - Data collection script
- `train_model.py` - Model training script
- `app.py` - Real-time recognition app
- `hand_landmarker.task` - MediaPipe hand detection model (critical dependency)

## Generated Files

These files are created during the workflow:
- `keypoint.csv` - Dataset of hand landmark data
- `keypoint_classifier.keras` - Trained sign language recognition model

## Setup Instructions

### 1. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 2. Verify Mandatory Files

Ensure the following files are present in your project directory:
- `collect_data.py`
- `train_model.py`
- `app.py`
- `hand_landmarker.task`

## Usage Workflow

### Step 1: Collect Training Data

Run the data collection tool:

```bash
python collect_data.py
```

Follow these steps:
1. Enter the **Class ID** (number) for the sign you want to collect (e.g., 0 for 'A', 1 for 'B', etc.)
2. Position your hand in front of the webcam showing the sign clearly
3. Press **'k'** to save each hand position (collect 10-20 samples per sign)
4. Press **'q'** when done collecting data for that sign
5. Repeat for all signs you want to recognize

### Step 2: Train the Model

Train the neural network:

```bash
python train_model.py
```

The script will:
- Load data from `keypoint.csv`
- Split into training and testing sets
- Train for up to 500 epochs (with EarlyStopping after 300 epochs)
- Save the trained model as `keypoint_classifier.keras`
- Display accuracy and classification report

### Step 3: Run Real-time Recognition

Start the real-time app:

```bash
python app.py
```

The app will:
- Open your webcam
- Detect your hand in real-time
- Recognize the sign you're showing
- Display the recognized letter with confidence
- Press **'q'** to quit

## Customization

### Modifying EarlyStopping

To change when EarlyStopping activates, edit `train_model.py`:

```python
# Change start_from_epoch to adjust when monitoring begins
early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, start_from_epoch=300)
```

### Adding More Signs

- Use any integer Class ID when collecting data
- The model automatically detects the number of unique classes
- Update the `labels` list in `app.py` to match your Class IDs with sign names

## Troubleshooting

### Webcam Not Working
- Ensure no other program is using your webcam
- Check if `cv2.VideoCapture(0)` needs to be changed to a different camera index

### No Hand Detection
- Ensure `hand_landmarker.task` is in the correct directory
- Position your hand clearly in front of the camera with good lighting

### Low Accuracy
- Collect more training samples (20+ per sign)
- Ensure consistent hand positioning
- Adjust the neural network architecture in `train_model.py`

## License

This project is open source and available under the MIT License.