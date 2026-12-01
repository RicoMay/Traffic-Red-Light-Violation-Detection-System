# 🚦 Traffic Red Light Violation Detection System

<div align="center">

**AI-Based Traffic Monitoring System Using YOLO and Computer Vision**

A desktop application integrated with Kaggle Cloud GPU for traffic video processing.

**Developed by May Me Me Zaw**

</div>

## 📌 1. Project Overview

The Traffic Red Light Violation Detection System is an AI-based traffic monitoring project developed to detect red traffic lights, identify vehicles, and process traffic footage using YOLO object detection and computer vision techniques.

The system provides a PyQt6 desktop application that supports local processing and remote processing through Kaggle Cloud GPU.

The cloud-based workflow allows users to upload traffic videos from their desktop application, process them using Kaggle GPU, and download the results for playback.

## 🎯 2. Project Objectives

- Detect red traffic lights using a custom-trained YOLO11s.pt model.
- Detect vehicles using a pre-trained YOLO11n.pt model in traffic footage.
- Configure a Region of Interest (ROI) line for traffic monitoring.
- Process traffic videos using Kaggle Cloud GPU.
- Integrate License Plate Recognition (YOLO pre-trained model) and FastplateOCR.
- Save and manage processing results.

## ✨ 3. Key Features

### Desktop Application

- PyQt6-based graphical user interface.
- Upload images and videos.
- Local YOLO model detection.
- Video preview and playback.
- Detection confidence configuration.
- Alert sound and event details.

### Kaggle Cloud Integration

- Upload traffic videos to Kaggle datasets.
- Execute remote processing using Kaggle GPU.
- Support NVIDIA Tesla T4 accelerator when available.
- Monitor processing progress.
- Download processed videos and event information.

### Automatic Library Installation

- Automatically check required Python libraries in the Kaggle environment.
- Automatically install Ultralytics if it is not already installed.
- Automatically install Fast Plate OCR with ONNX GPU support if it is not already installed.
- Import the required libraries after installation.
- Reduce the need for manual dependency installation in the Kaggle environment.

The automatic installation process is implemented in `main.py` using Python's `subprocess` module and `pip`.

**Note:** Kaggle Internet Access must be enabled for automatic package installation. Other required libraries, such as PyTorch, OpenCV, and NumPy, are expected to be available in the Kaggle runtime.

### Result Management

- Save processed video results.
- Store event information in JSON format.
- Generate processing summaries.
- Cache previous results to avoid repeated processing.

## 🛠️ 4. Technologies Used

| Technology         | Purpose                        |
| ------------------ | ------------------------------ |
| Python             | Main programming language      |
| YOLO (Ultralytics) | Object detection               |
| PyTorch            | Deep learning framework        |
| OpenCV             | Image and video processing     |
| NumPy              | Numerical operations           |
| PyQt6              | Desktop GUI development        |
| Kaggle API         | Cloud integration              |
| Kaggle GPU         | Remote model processing        |
| Fast Plate OCR     | License plate text recognition |

## 📂 5. Project Structure

```text
Traffic-Red-Light-Violation-Detection/
│
├── colorTest2.py
├── kaggle_runner2.py
├── main.py
├── result_cache.py
│
├── testvd.mp4
│
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore
```

## ⚙️ 6. Installation

### Prerequisites

- Python
- Git
- Kaggle Account
- Internet connection for Kaggle Cloud processing

### Step 1: Clone the Repository

```bash
git clone https://github.com/RicoMay/Traffic-Red-Light-Violation-Detection.git
```

### Step 2: Navigate to the Project

```bash
cd Traffic-Red-Light-Violation-Detection
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

Activate on Windows:

```bash
venv\Scripts\activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Prepare the YOLO Model

For local detection, place the required trained YOLO model in the project root directory.

The default model filename is:

```text
best.pt
```

The application uses this file as its default local model.

Model weights are not included in this repository. Obtain them separately from an authorized source.

## 🔑 7. Kaggle API Configuration

The application uses the Kaggle API to upload video datasets, execute kernels, and download processing results.

To configure Kaggle:

1. Create or sign in to your Kaggle account.
2. Generate your Kaggle API credentials.
3. Configure the credentials on your local computer.
4. Ensure that the required Kaggle model dataset and kernel are accessible.
5. Make sure the Kaggle account has access to the required GPU resources.

**Security Notice:** Never upload Kaggle API credentials, access tokens, or passwords to GitHub.

### Automatic Dependency Installation in Kaggle

The `main.py` file includes an automatic dependency installation mechanism for the Kaggle environment.

When the Kaggle kernel starts:

1. The script checks whether Ultralytics is installed.
2. If Ultralytics is missing, it automatically installs the required package using pip.
3. The script checks whether Fast Plate OCR is installed.
4. If Fast Plate OCR is missing, it automatically installs `fast-plate-ocr[onnx-gpu]`.
5. After installation, the script imports the required libraries and continues the processing workflow.

The installation commands used in `main.py` are:

```bash
pip install "ultralytics>=8.3"
pip install "fast-plate-ocr[onnx-gpu]"
```

This approach helps prepare the Kaggle environment automatically without requiring these packages to be manually installed before every kernel execution.

**Note:** Kaggle Internet Access must be enabled for automatic installation. PyTorch, OpenCV, and NumPy are expected to be available in the Kaggle runtime.

## ▶️ 8. How to Run

Start the desktop application:

```bash
python colorTest2.py
```

### Basic Workflow

1. Open the desktop application.
2. Upload a traffic image or video.
3. Select the desired processing mode.
4. Configure the ROI line when required.
5. Run local detection or Kaggle Cloud processing.
6. View the processed video and available results.

## 📊 9. Processing Outputs

The Kaggle processing pipeline supports the following output files:

| Output         | Description                     |
| -------------- | ------------------------------- |
| `result.mp4`   | Processed traffic video         |
| `events.json`  | Detection and event information |
| `summary.json` | Processing summary              |

Downloaded results are managed locally in the output directory and can be reused through the result cache.


## 🎬 Project Demonstration

Click the thumbnail below to watch the project demonstration.

<div align="center">

[![Traffic Red Light Violation Detection System](https://img.youtube.com/vi/01xZVWIt-s0/hqdefault.jpg)](https://www.youtube.com/watch?v=01xZVWIt-s0)

**Traffic Red Light Violation Detection System**

</div>


## 🚧 10. Current Limitations

- Local GPU performance depends on the computer hardware.
- Kaggle processing requires an internet connection.
- Cloud GPU availability depends on Kaggle resource availability.
- Detection accuracy depends on the quality and conditions of the input footage.
- License plate recognition accuracy depends on plate visibility and video quality.

## 🔮 11. Future Improvements

- Improve vehicle tracking and detection.
- Enhance red-light and stop-line crossing verification.
- Improve License Plate Recognition accuracy.
- Enhance OCR performance.
- Improve violation evidence capture.
- Develop a more comprehensive violation record management system.

## 👩‍💻 12. Developer

**May Me Me Zaw**

- 🎓 Yatanarpon Cyber City Technology University
- 💼 Internship Student – ALPRS Department
- 🤖 Interested in Artificial Intelligence and Computer Vision
- 💻 Aspiring Software Engineer

## 📜 13. License

This project is licensed under the MIT License.

See the LICENSE file for details.

<div align="center">

**⭐ Thank you for visiting this project!**

</div>
