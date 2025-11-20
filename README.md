# Industrial Motor Failure Prediction

A deep learning project that predicts when an industrial motor will fail by analyzing sensor data (vibration, temperature, sound). The goal is to alert maintenance teams before catastrophic failures occur, reducing downtime and costs.

## Project Overview

This project implements a CNN-LSTM hybrid deep learning model to predict motor failures using the NASA Bearing Dataset. The system analyzes vibration signals and extracts both time-domain and frequency-domain features to classify motors as healthy or faulty.

### Key Features

- **Data Loading**: Loads and preprocesses NASA Bearing Dataset
- **Feature Engineering**: Extracts time-domain (RMS, Kurtosis, Skewness) and frequency-domain (FFT, Spectral features) features
- **CNN-LSTM Model**: Hybrid architecture combining 1D CNNs for spatial patterns and bidirectional LSTMs for temporal patterns
- **Class Imbalance Handling**: Uses class weights to handle imbalanced datasets
- **Comprehensive Evaluation**: Metrics including Accuracy, Precision, Recall, F1-Score, and ROC-AUC
- **Visualization**: Prediction timelines, confusion matrices, ROC curves, and more

## Dataset

The project uses the **NASA Bearing Dataset** (1st_test), which contains:
- Run-to-failure data from bearing test rigs
- Vibration signals sampled at 20 kHz
- 8 sensor channels
- Clear failure progression over time
- 4 bearings tested under constant load

## Project Structure

```
pedictive maintainance/
├── data/
│   └── NASA_Bearing_Dataset/          # Dataset directory
├── src/
│   ├── data_loader.py                 # Data loading and preprocessing
│   ├── feature_engineering.py         # Feature extraction
│   ├── models.py                      # CNN-LSTM model architecture
│   └── utils.py                       # Helper functions
├── notebooks/
│   ├── 01_data_exploration.ipynb      # Data exploration and visualization
│   ├── 02_feature_engineering.ipynb   # Feature extraction and analysis
│   ├── 03_model_training.ipynb        # Model training
│   ├── 04_model_evaluation.ipynb      # Model evaluation
│   └── 05_complete_pipeline.ipynb     # End-to-end workflow
├── models/                            # Saved model checkpoints
├── results/                           # Evaluation results and plots
├── requirements.txt                   # Python dependencies
├── config.yaml                        # Configuration file
└── README.md                          # This file
```

## Installation

### Prerequisites

- Python 3.8 or higher
- pip or conda

### Steps

1. Clone the repository or navigate to the project directory:
```bash
cd "F:\dl\pedictive maintainance"
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Ensure the NASA Bearing Dataset is in the `data/NASA_Bearing_Dataset/` directory.

## Usage

### Quick Start

1. **Data Exploration** (Optional):
   - Open `notebooks/01_data_exploration.ipynb`
   - Run all cells to explore the dataset

2. **Feature Engineering**:
   - Open `notebooks/02_feature_engineering.ipynb`
   - Run all cells to extract features and create sequences
   - This will save processed data to `data/processed_sequences.npy` and `data/processed_labels.npy`

3. **Model Training**:
   - Open `notebooks/03_model_training.ipynb`
   - Run all cells to train the model
   - Model will be saved to `models/motor_failure_model.h5`

4. **Model Evaluation**:
   - Open `notebooks/04_model_evaluation.ipynb`
   - Run all cells to evaluate the model and generate visualizations

### Complete Pipeline

For a quick end-to-end test, use the complete pipeline notebook:
- Open `notebooks/05_complete_pipeline.ipynb`
- Run all cells to execute the complete workflow

## Configuration

Edit `config.yaml` to adjust hyperparameters:

```yaml
# Feature Engineering
features:
  window_size: 2048
  overlap: 0.5
  sequence_length: 100
  failure_threshold_hours: 24

# Model Architecture
model:
  input_features: 16
  cnn_filters: [32, 64, 128]
  lstm_units: 100
  lstm_layers: 2
  dropout_rate: 0.3

# Training
training:
  batch_size: 32
  epochs: 50
  learning_rate: 0.001
  validation_split: 0.2
  early_stopping_patience: 10
```

## Model Architecture

The CNN-LSTM hybrid model consists of:

1. **Input Layer**: Sequences of features (sequence_length, num_features)
2. **CNN Blocks**: 
   - 1D Convolutional layers with multiple filter sizes
   - Batch normalization
   - ReLU activation
   - Max pooling
   - Dropout
3. **LSTM Layers**: 
   - 2 stacked bidirectional LSTM layers
   - Dropout between layers
4. **Dense Layers**: 
   - Fully connected layer
   - Output layer with sigmoid activation (binary classification)

## Evaluation Metrics

The model is evaluated using:
- **Accuracy**: Overall correctness
- **Precision**: Avoid false alarms
- **Recall**: Catch actual failures (most critical, target >85%)
- **F1-Score**: Balance between precision and recall
- **ROC-AUC**: Area under the ROC curve

## Results

After training and evaluation, results are saved in the `results/` directory:
- Confusion matrix
- ROC curve
- Prediction timeline
- Training history
- Evaluation metrics

## Key Implementation Details

### Data Loading
- Parses timestamp-based file structure
- Handles text-based data format (space-separated values)
- Creates time-ordered sequences
- Identifies failure points

### Feature Engineering
- **Time-domain features**: RMS, Peak, Kurtosis, Skewness, Crest Factor, Variance, Mean
- **Frequency-domain features**: Dominant frequency, Spectral centroid, Spectral rolloff, Spectral flux, Bandwidth, Total power
- Data windowing with 50% overlap
- Feature scaling using StandardScaler

### Training Strategy
- Time-based train-test split (80-20)
- Class weights to handle imbalance
- Early stopping to prevent overfitting
- Learning rate reduction on plateau
- Model checkpointing

## Common Issues and Solutions

1. **Memory Error**: Reduce `SAMPLE_SIZE` in notebooks or process data in chunks
2. **Slow Training**: Reduce `epochs` or `batch_size` in config.yaml
3. **Low Recall**: Adjust class weights or failure threshold
4. **File Not Found**: Ensure dataset is in the correct directory

## Future Improvements

- Multi-class classification (specific fault types)
- Real-time prediction pipeline
- Integration with IoT sensors
- Advanced feature engineering (wavelet transforms)
- Hyperparameter optimization
- Model ensemble techniques

## References

- NASA Bearing Dataset: [NASA Prognostics Data Repository](https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/)
- Paper: "Bearing Data Set" by J. Lee et al., NASA Ames Research Center

## License

This project is for educational purposes.

## Contact

For questions or issues, please open an issue in the repository.

---

**Note**: This is a beginner-friendly project designed for learning predictive maintenance techniques. For production use, additional validation, testing, and optimization would be required.
