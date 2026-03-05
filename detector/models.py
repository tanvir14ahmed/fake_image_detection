from django.db import models

class LabeledImage(models.Model):
    image = models.ImageField(upload_to='labeled_images/')
    label = models.IntegerField(choices=[(0, 'Real'), (1, 'Fake')])
    uploaded_at = models.DateTimeField(auto_now_add=True)
