from PIL import Image, ImageChops, ImageEnhance
import numpy as np
import os

def convert_to_ela_image(path, quality=90):
    original = Image.open(path).convert('RGB')
    temp_path = path.replace(".", "_compressed.")
    original.save(temp_path, 'JPEG', quality=quality)
    compressed = Image.open(temp_path)

    ela_image = ImageChops.difference(original, compressed)
    extrema = ela_image.getextrema()
    max_diff = max([ex[1] for ex in extrema])
    if max_diff == 0: 
        max_diff = 1

    scale = 255.0 / max_diff
    ela_image = ImageEnhance.Brightness(ela_image).enhance(scale)
    ela_array = np.array(ela_image.resize((128, 128))).flatten() / 255.0

    os.remove(temp_path)
    return ela_array
