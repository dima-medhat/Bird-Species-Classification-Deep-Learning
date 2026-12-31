# Bird Species Classification

A deep learning project for classifying **30 bird species** from the CUB-200-2011 dataset. The project compares CNN models trained from scratch with ResNet50 transfer-learning models.

## Dataset

- Dataset: CUB-200-2011
- Selected classes: 30 bird species
- Total images: 1,701
- Training images: 720
- Validation images: 180
- Test images: 801

## Technologies

- Python
- TensorFlow / Keras
- NumPy
- Matplotlib
- Scikit-learn
- Jupyter Notebook / Google Colab

## Models

Seven model experiments were developed:

1. CNN Baseline V1
2. Augmented CNN V1
3. CNN Baseline V2
4. Augmented CNN V2
5. Augmented Baseline V2.2
6. ResNet50 Frozen
7. ResNet50 Fine-Tuned

## Validation Results

| Model | Accuracy (%) | Precision (%) | Recall (%) | F1-score (%) |
|---|---:|---:|---:|---:|
| CNN Baseline V1 | 17.22 | 15.49 | 17.22 | 15.00 |
| Augmented CNN V1 | 23.33 | 18.76 | 23.33 | 19.82 |
| CNN Baseline V2 | 28.89 | 26.63 | 28.89 | 25.98 |
| Augmented CNN V2 | 21.67 | 18.90 | 21.67 | 18.72 |
| Augmented Baseline V2.2 | 33.33 | 34.49 | 33.33 | 31.61 |
| ResNet50 Frozen | 63.33 | 60.40 | 63.33 | 60.53 |
| ResNet50 Fine-Tuned | 65.00 | 63.36 | 65.00 | 62.07 |

## Test Results

| Model | Accuracy (%) | Precision (%) | Recall (%) | F1-score (%) |
|---|---:|---:|---:|---:|
| ResNet50 Fine-Tuned | **66.04** | 66.76 | 67.73 | **65.64** |
| ResNet50 Frozen | 63.30 | 62.47 | 64.80 | 62.29 |
| Augmented Baseline V2.2 | 30.09 | 30.23 | 30.12 | 28.46 |
| Augmented CNN V2 | 24.22 | 24.61 | 25.56 | 23.40 |
| Augmented CNN V1 | 23.85 | 24.07 | 24.58 | 20.87 |
| CNN Baseline V2 | 21.97 | 23.51 | 22.60 | 21.82 |
| CNN Baseline V1 | 20.85 | 22.73 | 20.92 | 20.01 |

**Best model:** ResNet50 Fine-Tuned, with 66.04% test accuracy.

## Repository Structure

```text
Bird-Species-Classification-Deep-Learning/
├── CUB_200_2011_PROJECT.ipynb
├── External_images/
├── evaluation/
│   ├── CNN_Baseline_V1/
│   ├── Augmented_CNN_V1/
│   ├── CNN_Baseline_V2/
│   ├── Augmented_CNN_V2/
│   ├── Augmented_Baseline_V2.2/
│   ├── ResNet50_Frozen/
│   └── ResNet50_Fine_Tuned/
└── README.md
```

The dataset and saved model files may need to be downloaded or placed in the paths used by the notebook.

## How to Run

1. Clone or download this repository.
2. Open the notebook in Google Colab or Jupyter Notebook.
3. Install the required libraries if they are not already available.
4. Download the CUB-200-2011 dataset and place it in the location expected by the notebook.
5. Run the notebook cells in order.

## Load a Saved Model

After training and saving a model, it can be loaded with Keras:

```python
from tensorflow.keras.models import load_model

model = load_model("path/to/saved_model.keras")
```

To make a prediction, prepare the image using the **same image size and preprocessing steps used during training**, then pass the preprocessed image batch to the model:

```python
# image_batch must be preprocessed and have a batch dimension
predictions = model.predict(image_batch)
predicted_class_index = predictions[0].argmax()
print("Predicted class index:", predicted_class_index)
```

Use the class-name list from the notebook to convert the predicted index into a bird species name. For ResNet50, make sure to use the same ResNet50 preprocessing pipeline used by the trained model.

## External Images

Five external images were used for an additional prediction check. The source website was [Wikimedia Commons](https://commons.wikimedia.org/wiki/Main_Page).

For full image attribution, add the individual Wikimedia file-page links, creators, and licences for the images used.

## Limitations

- Fine-grained bird species can look very similar, making classification difficult.
- Some images contain complex backgrounds that may distract the models.
- The dataset is limited, and the number of validation images is small.
- The ResNet50 models use ImageNet pretrained weights; possible overlap between ImageNet and CUB images is a limitation.
- The external image check used only five images, so it is not a large-scale evaluation.

## Report

See the project report: **Bird Species Classification Report.pdf**.
