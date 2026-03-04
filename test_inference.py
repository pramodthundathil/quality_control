import sys
import os
import django
import base64

# Setup Django
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "myproject.settings")
django.setup()

from inspection.vit_inference import predict_frame

# Create a dummy white image in base64 to test inference
# 300x300 white jpeg base64
dummy_img = "iVBORw0KGgoAAAANSUhEUgAAASwAAAEsCAIAAAD2HxkiAAAABmJLR0QA/wD/AP+gvaeTAAAAjUlEQVR4nO3BMQEAAADCoPVPbQwfoAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAD4GjcUAAHbP/2CAAAAAElFTkSuQmCC"
label, score = predict_frame(f"data:image/jpeg;base64,{dummy_img}")
print(f"Result for empty image: {label} ({score})")
