"""Offline research checkpoint adapter, not a diagnostic tool. No weights bundled.
Use only your own trusted checkpoints and public/synthetic research images.
"""
import argparse,json
from pathlib import Path
from PIL import Image
import numpy as np

# Input contract: RGB 224x224, [0,1], no normalization beyond scaling.
def build_model(num_classes):
    import torch.nn as nn
    if not 2<=num_classes<=100: raise ValueError('num_classes must be 2–100')
    return nn.Sequential(nn.Conv2d(3,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
                         nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d(1),
                         nn.Flatten(),nn.Linear(32,num_classes))

def infer(checkpoint,image,num_classes=2):
    import torch
    checkpoint=Path(checkpoint)
    if not checkpoint.is_file() or checkpoint.stat().st_size>32*1024*1024:
        raise ValueError('Use your own compatible state_dict checkpoint under 32 MiB.')
    model=build_model(num_classes)
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True),strict=True)
    model.eval()
    with Image.open(image) as im:
        if im.format not in {'JPEG','PNG'} or im.width*im.height>20_000_000:
            raise ValueError('Use a JPEG/PNG research image under 20 MP.')
        arr=np.array(im.convert('RGB').resize((224,224)),dtype=np.float32)/255
    x=torch.from_numpy(arr).permute(2,0,1).unsqueeze(0)
    with torch.inference_mode(): scores=model(x).softmax(dim=1)[0].tolist()
    return {'class_scores':scores,'note':'Unvalidated research model output. Not disease probabilities or clinical interpretation.'}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('checkpoint');p.add_argument('image');p.add_argument('--classes',type=int,default=2);a=p.parse_args()
    print(json.dumps(infer(a.checkpoint,a.image,a.classes),indent=2))
if __name__=='__main__': main()
