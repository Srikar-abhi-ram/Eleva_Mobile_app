from PIL import Image
import numpy as np
import io
import random
import os


def image_to_pil(image_bytes: bytes) -> Image.Image:
    """Convert raw bytes to a PIL RGB image"""
    return Image.open(io.BytesIO(image_bytes)).convert('RGB')


def mask_to_png_bytes(mask: np.ndarray) -> bytes:
    """Convert a segmentation mask (HxW) into a color PNG (bytes)"""
    h, w = mask.shape
    palette = _get_default_palette()

    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for cls_id, color in enumerate(palette):
        if cls_id > mask.max():
            break
        mask_idx = mask == cls_id
        rgb[mask_idx] = color

    img = Image.fromarray(rgb)
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return buf.getvalue()


def overlay_mask_on_image(pil_image: Image.Image, mask: np.ndarray, alpha: float = 0.6) -> bytes:
    """Blend segmentation mask with original image and return PNG bytes"""
    color_mask = Image.open(io.BytesIO(mask_to_png_bytes(mask))).convert('RGBA')
    base = pil_image.convert('RGBA')
    blended = Image.blend(base, color_mask, alpha=alpha)

    buf = io.BytesIO()
    blended.save(buf, format='PNG')
    return buf.getvalue()


def save_bytes_to_file(bytes_data: bytes, path: str):
    """Save raw bytes to file"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        f.write(bytes_data)


def _get_default_palette():
    """Generate a fixed random color palette for up to 256 classes"""
    random.seed(0)
    palette = []
    for i in range(256):
        palette.append((random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)))
    return palette


def extract_class_images(pil_image, mask, id2label, target_classes=None):
    """
    Extract separate images for each target class with white background.
    Returns dict: {class_name: Image}
    """
    np_img = np.array(pil_image)
    h, w, _ = np_img.shape
    white_bg = np.ones((h, w, 3), dtype=np.uint8) * 255

    outputs = {}
    for cls_id, cls_name in id2label.items():
        if target_classes and cls_name not in target_classes:
            continue

        cls_mask = (mask == cls_id)
        if cls_mask.sum() == 0:
            continue

        out_img = white_bg.copy()
        out_img[cls_mask] = np_img[cls_mask]
        outputs[cls_name] = Image.fromarray(out_img)

    return outputs
