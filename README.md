# ADAPT-Wild
### Adaptive Detection and Classification Pipeline for Wildlife Monitoring

## Overview
ADAPT-Wild is a camera-trap wildlife monitoring research project
using object detection, species classification, confidence analysis,
adaptive routing and temporal aggregation.

## Dataset
Caltech Camera Traps (CCT).

The research experiment uses 11 wildlife species classes and
a frozen sequence-level training, validation and test split.

Dataset images are not included in this repository.

## Model Architecture
- Species classifier: ResNet-50
- Pretrained weights: ImageNet-1K V2
- Number of species classes: 11
- Input resolution: 224 x 224
- Object detector: YOLOv8 Nano
- Confidence calibration: Temperature scaling
- Temporal analysis: Majority and confidence-weighted voting

## Repository Structure
- app/: Streamlit application and dashboard versions
- species_classifier/: Model configurations, class mapping and logs
- detection/: YOLO detector weights
- experiments/: Experiment organization
- results/: Evaluation metrics, reports and figures
- documentation/: Project documentation

## Reported Baseline Results
- Test accuracy: 94.16%
- Macro F1-score: 72.28%
- Weighted F1-score: 93.99%
- Test images: 1,730
- Test sequences: 1,523

## Additional Experiments
- Temperature scaling and calibration
- Selective prediction and risk-coverage analysis
- Adaptive confidence-threshold routing
- Temporal aggregation
- Ablation experiments
- Species-wise error analysis

## Important Model Files
The ResNet-50 checkpoint files are not included because of their
large size. Keep the required checkpoint in a secure external
location and configure the application to access it.

The YOLOv8 Nano weights are included under detection/yolo/.

## Installation
git clone https://github.com/2300032506-nithin/ADAPT-Wild.git
cd ADAPT-Wild
pip install -r requirements.txt

## Running the Application
streamlit run app/app.py

Ensure the required ResNet-50 checkpoint and configuration paths
are correctly set before running the application.

## Reproducibility
The repository includes selected experiment configurations,
evaluation metrics, calibration reports and publication figures.
The original dataset, image crops and large classifier checkpoints
are maintained separately.

## Research Note
The reported results refer to the saved CCT experiment artifacts.
YOLO object detection and ResNet-50 species classification are
separate components; YOLO COCO detections should not be interpreted
as fine-grained predictions from the 11-class species classifier.

## License
Add the appropriate project and dataset licenses before public
redistribution.
