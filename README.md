# ML Based Fake Image Detection System

## Overview
This is a Machine Learning based web application built with Django designed to detect whether an image is authentic ("Real") or manipulated/AI-generated ("Fake").

## Is this a Machine Learning Project?
**Yes.** The core logic of the application relies on an artificial intelligence model to classify images based on digital forensic features, rather than using hardcoded rules.

## How it Works (Sample Workflow)

1. **User Upload**: A user uploads an image file through the web UI.
2. **Error Level Analysis (ELA) Processing**: Before the ML model looks at the image, the system applies an algorithm called Error Level Analysis.
   - It resaves the uploaded image at a known lower JPEG quality (e.g., 90%).
   - It computes the visual difference between the original image and this compressed copy. 
   - *Why?* If an image was Photoshopped or manipulated, the doctored areas usually have different compression levels than the original background. ELA highlights these discrepancies.
3. **Feature Extraction**: The resulting ELA image is brightened, resized to a consistent 128x128 pixel square, and flattened into a 1-dimensional mathematical array (a large list of numbers representing the pixels).
4. **Machine Learning Inference**: This array of numbers is fed directly into the trained ML classification model.
5. **Prediction**: The model evaluates the numerical patterns against what it learned during training, outputs a binary classification (`0` for Real, `1` for Fake), and displays the result to the user.

## Technical Details

### Which ML Model is Used?
The project uses a **Random Forest Classifier**. A Random Forest operates by constructing a multitude of decision trees at training time and outputting the class that is the mode of the classes (in this case, Real vs Fake) of the individual trees. It is highly effective for tabular data and general classification tasks.

### Which Library is the Model Based On?
The ML implementation relies on several key Python libraries:
- **`scikit-learn`** (sklearn): This is the core ML library used to initialize, train, and run the `RandomForestClassifier`.
- **`Pillow`** (PIL) & **`ImageChops`**: Used for all the image manipulation and calculating the Error Level Analysis differences.
- **`numpy`**: Used to convert the processed images into mathematical arrays that the ML model can understand.
- **`joblib`**: Used to serialize (save) and deserialize (load) the trained model file (`fake_image_model.pkl`) so it doesn't have to be retrained every time the server starts.

## Application Architecture
- **Framework**: Django (Python)
- **Database**: SQLite (Default Django configuration, used to store uploaded labeled training data).
- **Frontend**: Custom HTML/Vanilla CSS utilizing a premium Dark Metallic / Glassmorphism aesthetic.
## Model Retraining
The Fake Image Detection System features a dynamic retraining capability that allows the Random Forest model to continuously learn and improve over time. As new deepfake techniques or image manipulation methods emerge, administrators or users can upload newly labeled "Real" or "Fake" images directly through the web interface. When an image is uploaded to the training dataset, it is securely stored along with its classification label in the SQLite database. By clicking the "Retrain AI Model" button, the system triggers a background process that sweeps through the entire accumulated database of labeled images. It extracts the Error Level Analysis (ELA) features from every single image in the dataset and constructs a new feature matrix (`X`) and label vector (`y`). The system then initializes a fresh `RandomForestClassifier` and calls the `fit(X, y)` function to train a brand-new decision tree ensemble on this updated, comprehensive dataset. Once the model converges and the training is complete, the old model is overwritten, and the new model is serialized to disk using `joblib` (saving it as `fake_image_model.pkl`). From that moment forward, the live application immediately begins utilizing the newly trained model for all future user uploads, ensuring the detection capabilities remain robust, accurate, and up-to-date without requiring a server restart or developer intervention.
