from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.responses import JSONResponse, Response
import numpy as np
import io
from app.models import ModelManager
from app.utils import image_to_pil, mask_to_png_bytes, overlay_mask_on_image, save_bytes_to_file, extract_class_images

app = FastAPI(title="Outfit Segmentation API")

# Singleton model manager
model_mgr = ModelManager()


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/segment")
async def segment(
    image: UploadFile = File(...),
    backend: str = Query("segformer", regex="^(segformer|mmseg)$"),
    return_overlay: bool = Query(False)
):
    try:
        contents = await image.read()
        pil_img = image_to_pil(contents)

        # Run prediction
        mask, id2label = await model_mgr.predict(pil_img, backend=backend)

        result = {
            "labels": id2label,
            "mask_shape": mask.shape
        }

        files_out = {}

        mask_bytes = mask_to_png_bytes(mask)
        files_out["mask.png"] = mask_bytes

        if return_overlay:
            overlay_bytes = overlay_mask_on_image(pil_img, mask)
            files_out["overlay.png"] = overlay_bytes

        for fname, fbytes in files_out.items():
            save_bytes_to_file(fbytes, f"outputs/{fname}")

        return JSONResponse(content={"result": result, "saved_files": list(files_out.keys())})

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/segment-clothes")
async def segment_clothes(image: UploadFile = File(...)):
    try:
        contents = await image.read()
        pil_img = image_to_pil(contents)

        # Run model
        mask, id2label = await model_mgr.predict(pil_img, backend="segformer")

        # Clothing-related ADE20K classes (expand as needed)
        clothing_classes = ["shirt", "pants", "shorts", "skirt", "dress", "jacket", "coat", "t-shirt"]

        extracted = extract_class_images(pil_img, mask, id2label, target_classes=clothing_classes)
        # Debug print
        detected_classes = set([id2label[i] for i in np.unique(mask)])
        print("Detected classes in this image:", detected_classes)

        files_out = {}
        for cls_name, img in extracted.items():
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            files_out[f"{cls_name}.png"] = buf.getvalue()
            save_bytes_to_file(buf.getvalue(), f"outputs/{cls_name}.png")

        return JSONResponse(content={"extracted_files": list(files_out.keys())})

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
