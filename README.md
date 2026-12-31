
# Bird Species Classification Using Deep Learning

A deep learning project for classifying **30 bird species** using a subset of the CUB-200-2011 dataset. Seven models were developed and compared, including five CNNs trained from scratch and two ResNet50 transfer-learning models.

## Dataset

- **Dataset:** CUB-200-2011
- **Selected classes:** 30 bird species
- **Total images:** 1,701
- **Training images:** 720
- **Validation images:** 180
- **Test images:** 801
- **Image size:** 224 × 224 pixels

The training and validation sets were created from the official training data using an 80/20 stratified split with random seed 42. The official test set was kept separate for final evaluation.

## Technologies and Libraries

| Library / Tool | Purpose |
|---|---|
| Python | Main programming language |
| TensorFlow | Deep learning framework |
| Keras | Building, training, and loading models |
| NumPy | Numerical operations and array processing |
| Pillow (PIL) | Loading, resizing, and processing images |
| Matplotlib | Visualizing training curves and results |
| Scikit-learn | Data splitting and evaluation metrics |
| Jupyter Notebook | Developing and running experiments |
| Google Colab | Cloud-based development and GPU training |

## Models

Seven model experiments were developed:

1. CNN Baseline V1
2. Augmented CNN V1
3. CNN Baseline V2
4. Augmented CNN V2
5. Augmented Baseline V2.2
6. ResNet50 Frozen
7. ResNet50 Fine-Tuned

The five CNN models were trained from scratch. The two ResNet50 models used ImageNet-pretrained weights, with one frozen backbone and one fine-tuned convolutional stage.

## Validation Results

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|
| CNN Baseline V1 | 17.22% | 15.49% | 17.22% | 15.00% |
| Augmented CNN V1 | 23.33% | 18.76% | 23.33% | 19.82% |
| CNN Baseline V2 | 28.89% | 26.63% | 28.89% | 25.98% |
| Augmented CNN V2 | 21.67% | 18.90% | 21.67% | 18.72% |
| Augmented Baseline V2.2 | 33.33% | 34.49% | 33.33% | 31.61% |
| ResNet50 Frozen | 63.33% | 60.40% | 63.33% | 60.53% |
| ResNet50 Fine-Tuned | 65.00% | 63.36% | 65.00% | 62.07% |

## Test Results

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|
| ResNet50 Fine-Tuned | **66.04%** | 66.76% | 67.73% | **65.64%** | 64.26% |
| ResNet50 Frozen | 63.30% | 62.47% | 64.80% | 62.29% | 61.16% |
| Augmented Baseline V2.2 | 30.09% | 30.23% | 30.12% | 28.46% | 28.71% |
| Augmented CNN V2 | 24.22% | 24.61% | 25.56% | 23.40% | 22.39% |
| Augmented CNN V1 | 23.85% | 24.07% | 24.58% | 20.87% | 20.69% |
| CNN Baseline V2 | 21.97% | 23.51% | 22.60% | 21.82% | 21.82% |
| CNN Baseline V1 | 20.85% | 22.73% | 20.92% | 20.01% | 20.00% |

**Best-performing model:** ResNet50 Fine-Tuned, achieving 66.04% test accuracy and 65.64% macro F1-score.

## Repository Structure

```text
Bird-Species-Classification-Deep-Learning/
│
├── Evaluation/
│   ├── Augmented_CNN_Baseline_V1/
│   ├── Augmented_CNN_Baseline_V2/
│   ├── Augmented_CNN_Baseline_V2.2/
│   ├── CNN_Baseline_V1/
│   ├── CNN_Baseline_V2/
│   ├── ResNet_Fine_Tuned/
│   └── ResNet_Frozen/
│
├── External_images/
│
├── CUB_200_2011_Project_Bird_Species_Classification.ipynb
└── README.md
```

## How to Run

1. Clone or download this repository.
2. Open the project notebook using Google Colab or Jupyter Notebook.
3. Select a GPU runtime for faster training (recommended).
4. Install the required libraries if needed:

```bash
pip install tensorflow numpy pillow matplotlib scikit-learn
```

5. Download the CUB-200-2011 dataset and place it in the path expected by the notebook.
6. Run the notebook cells in order.

## Project Files and Resources

The complete project resources are available in Google Drive, including:

- **Model Weights and Checkpoints:** Saved weights and checkpoints for all seven trained models.
- **Evaluation Results:** Validation and test results, evaluation metrics, confusion matrices, and other model evaluation outputs.
- **Dataset Images:** Original and resized images for the 30 selected bird species.
- **External Images:** Five additional images used to test the final model.
- **Dataset Metadata:** Supporting metadata and information related to the dataset.

**Google Drive:** [Access All Project Files and Resources](https://drive.google.com/drive/folders/1A5MUoyuj0wmr-dOUZPw0Ya4QglNBjEWV?usp=sharing)

## Loading and Using a Saved Model

After downloading a saved Keras model, it can be loaded using:

```python
from tensorflow.keras.models import load_model

# Load the trained model
model = load_model("path/to/saved_model.keras")
```

To make a prediction, prepare an image using the same image size and preprocessing steps used during training.

```python
# image_batch should contain the preprocessed image
# and have a batch dimension.

# Get prediction scores
predictions = model.predict(image_batch)

# Find the index of the highest prediction score
predicted_class_index = predictions[0].argmax()

# Convert the index into the bird species name
predicted_class = class_names[predicted_class_index]

# Display the predicted bird species
print("Predicted Bird:", predicted_class)
```

**Explanation:**
- `model.predict()` generates prediction scores for the input image.
- `argmax()` finds the index of the highest prediction score.
- `class_names` converts that index into the corresponding bird species name.

**Note:** The input image must follow the same preprocessing pipeline used during training. ResNet50 uses its ImageNet preprocessing pipeline, while the CNN models use their own standardization.

## External Image Evaluation

The selected ResNet50 Fine-Tuned model was tested on five external images.

- Correct predictions: 2
- Incorrect predictions: 3
- Accuracy: 40%

The external images were sourced from [Wikimedia Commons](https://commons.wikimedia.org/wiki/Main_Page).

## Project Links

- **GitHub Repository:** [Bird Species Classification – GitHub](https://github.com/dima-medhat/Bird-Species-Classification-Deep-Learning)
- **Google Colab Notebook:** [Open Project Notebook in Google Colab](https://colab.research.google.com/drive/1ih_hNwbTRa8TCNvKOek7iKBgrGNtDmQk?usp=sharing)
- **Google Drive Folder:** [Project Files, Model Weights, Checkpoints, Evaluation Results, and Dataset Images](https://drive.google.com/drive/folders/1A5MUoyuj0wmr-dOUZPw0Ya4QglNBjEWV?usp=sharing)

## Challenges and Limitations

- Similar-looking bird species make fine-grained classification challenging.
- Complex backgrounds, lighting, and different bird poses can affect predictions.
- The training dataset is limited, with 720 training images across 30 species.
- The validation set contains only six images per species.
- ImageNet pretraining may involve overlap with images in the CUB dataset.
- Only five external images were used for additional evaluation.

## References

1. [CUB-200-2011 Dataset](https://www.vision.caltech.edu/datasets/cub_200_2011/)
2. [ResNet50 – TensorFlow Documentation](https://www.tensorflow.org/api_docs/python/tf/keras/applications/ResNet50)
3. [Wikimedia Commons](https://commons.wikimedia.org/wiki/Main_Page)

