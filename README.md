
# Bird Species Classification

A deep learning project for classifying **30 bird species** using the CUB-200-2011 dataset. This project compares CNN models trained from scratch with ResNet50 transfer-learning models.

## Dataset

- **Dataset:** CUB-200-2011
- **Selected classes:** 30 bird species
- **Total images:** 1,701
- **Training images:** 720
- **Validation images:** 180
- **Test images:** 801

## Technologies and Libraries

| Library / Tool | Purpose |
|---|---|
| Python | Main programming language |
| TensorFlow | Deep learning framework |
| Keras | Building, training, and loading CNN and ResNet50 models |
| NumPy | Numerical operations and array manipulation |
| Pillow (PIL) | Opening, resizing, and processing images |
| Matplotlib | Plotting training curves and evaluation results |
| Scikit-learn | Classification metrics, confusion matrices, and data splitting |
| Jupyter Notebook | Developing and running experiments |
| Google Colab | Cloud-based notebook environment |

**Additional tools:** Google Drive for storing and accessing project files and datasets, if used.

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

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| CNN Baseline V1 | 17.22% | 15.49% | 17.22% | 15.00% |
| Augmented CNN V1 | 23.33% | 18.76% | 23.33% | 19.82% |
| CNN Baseline V2 | 28.89% | 26.63% | 28.89% | 25.98% |
| Augmented CNN V2 | 21.67% | 18.90% | 21.67% | 18.72% |
| Augmented Baseline V2.2 | 33.33% | 34.49% | 33.33% | 31.61% |
| ResNet50 Frozen | 63.33% | 60.40% | 63.33% | 60.53% |
| ResNet50 Fine-Tuned | 65.00% | 63.36% | 65.00% | 62.07% |

## Test Results

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| ResNet50 Fine-Tuned | **66.04%** | 66.76% | 67.73% | **65.64%** |
| ResNet50 Frozen | 63.30% | 62.47% | 64.80% | 62.29% |
| Augmented Baseline V2.2 | 30.09% | 30.23% | 30.12% | 28.46% |
| Augmented CNN V2 | 24.22% | 24.61% | 25.56% | 23.40% |
| Augmented CNN V1 | 23.85% | 24.07% | 24.58% | 20.87% |
| CNN Baseline V2 | 21.97% | 23.51% | 22.60% | 21.82% |
| CNN Baseline V1 | 20.85% | 22.73% | 20.92% | 20.01% |

**Best-performing model:** ResNet50 Fine-Tuned, achieving 66.04% test accuracy.



## How to Run

1. Clone or download this repository.
2. Open the notebook using Google Colab or Jupyter Notebook.
3. Select a GPU runtime for faster training (recommended).
4. Install the required libraries if needed.
5. Download the CUB-200-2011 dataset and place it in the path expected by the notebook.
6. Run the notebook cells in order.



## Loading a Saved Model

A saved Keras model can be loaded using:

```python
from tensorflow.keras.models import load_model

# Load the trained model
model = load_model("path/to/saved_model.keras")
```

To make a prediction, prepare an image using the same image size and preprocessing steps used during training.

```python
# image_batch should contain the preprocessed image
# and have a batch dimension.

# Get prediction scores for the image
predictions = model.predict(image_batch)

# Find the index of the class with the highest prediction score
predicted_class_index = predictions[0].argmax()

# Convert the predicted index into the bird species name
predicted_class = class_names[predicted_class_index]

# Display the predicted bird species
print("Predicted Bird:", predicted_class)
```

**Note:** `argmax()` finds the index of the highest prediction score, while `class_names` uses that index to retrieve the corresponding bird species name.

For ResNet50, use the same preprocessing pipeline used during training.


## External Images

Five external images were used to test the best model. The images were sourced from [Wikimedia Commons](https://commons.wikimedia.org/wiki/Main_Page).

Individual image-page links, creator names, and licence information should be added for complete attribution.

## Limitations

- Some bird species have very similar visual features, making fine-grained classification challenging.
- Complex backgrounds, such as trees, water, and people, may affect model predictions.
- The dataset is limited, and the validation set is relatively small.
- ResNet50 uses ImageNet pretrained weights, so possible overlap between ImageNet and CUB images is a limitation.
- The external image evaluation included only five images.

## Project Report

See **Bird Species Classification Report.pdf** for the full project explanation, experiments, and evaluation.
