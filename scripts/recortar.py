from PIL import Image
from torchvision.transforms import functional as F

class CropFocused:
    def __init__(self, top_pct=0.15, left_pct=0.25, right_pct=0.25):
        self.top_pct = top_pct
        self.left_pct = left_pct
        self.right_pct = right_pct
        
    def __call__(self, img):
        if isinstance(img, Image.Image):
            w, h = img.size
        else:
            _, h, w = img.shape
            
        top = int(h * self.top_pct)
        left = int(w * self.left_pct)
        height = h - top  # Mantiene hasta el ras del suelo
        width = w - left - int(w * self.right_pct)
        
        return F.crop(img, top, left, height, width)