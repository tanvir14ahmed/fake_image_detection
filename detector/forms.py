from django import forms
from .models import LabeledImage
from .models import LabeledImage

class ImageUploadForm(forms.Form):
    image = forms.ImageField()

class LabeledImageForm(forms.ModelForm):
    class Meta:
        model = LabeledImage
        fields = ['image', 'label']
