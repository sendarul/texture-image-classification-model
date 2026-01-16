# Texture Recognition with Vision Transformers

This project fine-tunes Google's Vision Transformer (ViT) on the [Describable Textures Dataset (DTD)](https://www.robots.ox.ac.uk/~vgg/data/dtd/) to recognize 47 different texture categories (e.g., chequered, fibrous, honeycomb).

## Features
- Fine-tunes `google/vit-base-patch16-224` for texture classification.
- Uses Hugging Face `transformers` and `datasets` libraries.
- Command-line interface (CLI) for easy training and inference.
- GPU acceleration support (if available).

## Installation

1.  **Clone the repository** (if applicable) or download the files.

2.  **Create a virtual environment** (recommended):
    ```bash
    python -m venv venv
    # Windows
    .\venv\Scripts\activate
    # macOS/Linux
    source venv/bin/activate
    ```

3.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

The `texture_classifier.py` script serves as the main entry point.

### Training
To train the model on the DTD dataset:

```bash
python texture_classifier.py train --epochs 2 --batch_size 32
```
This will download the dataset, preprocess it, fine-tune the model, and save the results to `./material_robot_model`.

### Inference (Prediction)
To classify an image using the trained model:

```bash
python texture_classifier.py predict "https://example.com/texture.jpg"
# OR a local file
python texture_classifier.py predict "./my_texture.jpg"
```

If you haven't trained the model yet and just want to test the script structure (it will fail to load the specific fine-tuned head unless you train first, or point it to a pre-trained model):
```bash
python texture_classifier.py predict --model_dir google/vit-base-patch16-224 "https://example.com/image.jpg"
```
*Note: Using the base model without fine-tuning will yield ImageNet classes, not texture classes.*

## Project Structure
- `texture_classifier.py`: Main execution script.
- `requirements.txt`: Python package dependencies.
- `material_robot_model/`: Default output directory for trained models.
