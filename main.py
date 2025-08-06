from typing import Annotated, Any
import io
import asyncio
import base64
import functools
from PIL import Image
from fastapi import Depends, FastAPI, Request, File
from pydantic import BaseModel
import torch
from huggingface_hub import hf_hub_download
from rxnscribe import MolDetect
import warnings 
warnings.filterwarnings('ignore')

app = FastAPI(
    title="Mol Detect API",
    description="Detect molecule structure from image",
    version="1.0.0",
)
class DetectParam(BaseModel):
    base64_image: str

ckpt_path = hf_hub_download("Ozymandias314/MolDetectCkpt", "best_hf.ckpt")

@functools.cache
def get_model():
    return MolDetect(ckpt_path, device=torch.device("cuda" if torch.cuda.is_available() else "cpu"), coref=False)

@app.post('/detect')
async def detect(
    params: DetectParam,
) -> Any:
    bytes = base64.b64decode(params.base64_image)
    buf = io.BytesIO(bytes)
    image = Image.open(buf).convert("RGB")
    model = MolDetect(ckpt_path, device=torch.device("cuda" if torch.cuda.is_available() else "cpu"), coref=False)
    loop = asyncio.get_running_loop()
    predict_image = functools.partial(model.predict_image, molscribe=True)
    return await loop.run_in_executor(None, predict_image, image)
    
