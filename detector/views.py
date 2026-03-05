from django.shortcuts import render, redirect
from django.http import HttpResponse
from .forms import ImageUploadForm, LabeledImageForm
from .models import LabeledImage
from .ela_utils import convert_to_ela_image

from sklearn.ensemble import RandomForestClassifier
import joblib
import os

# Path to saved model
MODEL_PATH = 'detector/fake_image_model.pkl'

# Load model globally if exists
model = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None


def analyze_with_ai(image_path):
    features = convert_to_ela_image(image_path)
    if model:
        prediction = model.predict([features])[0]
        return "Fake" if prediction == 1 else "Real"
    else:
        return "AI model not trained yet."


def home(request):
    result = None
    if request.method == 'POST':
        form = ImageUploadForm(request.POST, request.FILES)
        if form.is_valid():
            image = form.cleaned_data['image']
            image_path = os.path.join('media', image.name)
            os.makedirs('media', exist_ok=True)
            with open(image_path, 'wb+') as f:
                for chunk in image.chunks():
                    f.write(chunk)
            result = analyze_with_ai(image_path)
    else:
        form = ImageUploadForm()
    return render(request, 'index.html', {'form': form, 'result': result})


def upload_labeled_image(request):
    if request.method == 'POST':
        form = LabeledImageForm(request.POST, request.FILES)
        if form.is_valid():
            form.save()
            context = {
                'title': 'Success',
                'heading': 'Image Uploaded!',
                'message': 'Your labeled image has been saved successfully to the dataset.'
            }
            return render(request, 'success.html', context)
    else:
        form = LabeledImageForm()
    return render(request, 'upload_labeled_image.html', {'form': form})


def retrain_model(request):
    images = LabeledImage.objects.all()
    X, y = [], []

    for img in images:
        try:
            features = convert_to_ela_image(img.image.path)
            X.append(features)
            y.append(img.label)
        except Exception as e:
            print("❌ Error processing image:", img.image.name, e)

    if not X:
        context = {
            'title': 'Error',
            'heading': 'No Data Available',
            'message': 'There is no training data available. Please upload some images first.'
        }
        return render(request, 'success.html', context)

    clf = RandomForestClassifier()
    clf.fit(X, y)
    joblib.dump(clf, MODEL_PATH)

    # Reload the new model globally
    global model
    model = clf

    context = {
        'title': 'Success',
        'heading': 'Model Retrained!',
        'message': 'The Random Forest model has been successfully retrained with the latest dataset.'
    }
    return render(request, 'success.html', context)
