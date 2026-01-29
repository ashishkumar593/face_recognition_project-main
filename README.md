# Face Recognition Project

A Python-based face recognition system that detects and recognizes faces using OpenCV and machine learning techniques.

## Features

- Real-time face detection using Haar Cascade classifiers
- Face recognition from webcam or image files
- Attendance tracking system with CSV export
- Easy-to-use interface for adding new faces to the database

## Project Structure

```
face_recognition_project/
├── app.py                           # Main application
├── add_faces.py                     # Script to add faces to database
├── test.py                          # Testing script
├── requirements.txt                 # Project dependencies
├── README.md                        # This file
├── Attendance/                      # Attendance records directory
│   └── Attendance_07-04-2023.csv   # Sample attendance log
└── data/                            # Data directory
    └── haarcascade_frontalface_default.xml  # Pre-trained Haar Cascade model
```

## Installation

### Prerequisites
- Python 3.7 or higher
- Webcam (for real-time detection)

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd face_recognition_project
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Add Faces to Database
```bash
python add_faces.py
```
This script captures images of new individuals and stores them for recognition.

### Run the Main Application
```bash
python app.py
```
Starts the face recognition system with real-time detection and attendance tracking.

### Run Tests
```bash
python test.py
```
Executes test cases to verify functionality.

## Dependencies

See [requirements.txt](requirements.txt) for a complete list of required packages. Common dependencies include:
- OpenCV (cv2)
- NumPy
- Pandas (for CSV handling)

## Attendance Tracking

Recognized faces are logged with timestamps in CSV files stored in the `Attendance/` directory.

## Technical Details

- **Face Detection**: Uses Haar Cascade classifier for efficient real-time face detection
- **Model**: Pre-trained classifier from OpenCV (`haarcascade_frontalface_default.xml`)

## Future Enhancements

- Deep learning-based face recognition (e.g., FaceNet, VGGFace)
- Database integration for better data management
- Web interface for easier administration
- Multi-face tracking and identification

