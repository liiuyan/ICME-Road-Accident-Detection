"""Render the two paper examples with a shared positive-sample LayerCAM scale."""
import copy
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image, ImageDraw
from layout import write

SAMPLES = ("final_test/Accident/accident/dataset1-accident(300).png",
           "final_test/Non_accident/dataset1-nonaccident(661).png")


def attribution(grid, head, geometry):
    # The paper differentiates the effective positive logit at model.4.
    # The original figure uses CPU pooling and gradients, including when the detector runs on CUDA.
    if next(head.parameters()).device.type != "cpu":
        head = copy.deepcopy(head).cpu().eval()
    with torch.enable_grad():
        feature = grid.detach().cpu().clone().requires_grad_()
        pooled = torch.cat([F.adaptive_avg_pool2d(feature,1).flatten(), F.adaptive_max_pool2d(feature,1).flatten()])
        logits, _, _ = head([dict(pooled=pooled)])
        grad, = torch.autograd.grad(logits.sum(), feature)
        heat = (grad.relu() * feature.detach().relu()).sum(0)[None,None]
        coords = torch.arange(-4,5,dtype=torch.float32)
        xx, yy = torch.meshgrid(coords,coords,indexing="ij")
        kernel = torch.exp(-(xx.square()+yy.square())/(2*2.2**2))
        kernel = (kernel / kernel.sum())[None,None]
        heat = F.conv2d(F.pad(heat,(4,4,4,4),mode="reflect"),kernel)
        canvas = F.interpolate(heat, size=tuple(geometry["input_hw"]),mode="bilinear",align_corners=False)
        left,top,_,_ = geometry["padding_ltrb"]
        rh,rw = geometry["resize_hw"]
        crop = canvas[:,:,top:top+rh,left:left+rw]
        return F.interpolate(crop,size=tuple(geometry["original_hw"]),mode="bilinear",align_corners=False)[0,0].detach().cpu().numpy()


def render(dest, data, examples):
    dest.mkdir(parents=True,exist_ok=True)
    ceiling = max(float(np.percentile(examples[SAMPLES[0]][0],99.5)), 1e-6)
    canvas = Image.new("RGB",(1080,472),"white")
    draw = ImageDraw.Draw(canvas)
    info = []
    for i,key in enumerate(SAMPLES):
        cam, boxes, stats = examples[key]
        with Image.open(data/key) as source:
            image = source.convert("RGB")
        detected = image.copy()
        pen = ImageDraw.Draw(detected)
        for j,b in reversed(list(enumerate(boxes))):
            pen.rectangle(b[:4],outline="red" if j==0 else "orange",width=max(2,image.width//220))
        x = np.clip(cam/ceiling,0,1)
        jet = np.stack([np.clip(1.5-abs(4*x-c),0,1) for c in (3,2,1)],axis=-1)
        # The paper quantizes the heatmap before blending it with the source image.
        heat_rgb = (255 * jet).astype(np.uint8)
        blend = .55 * np.asarray(image, dtype=np.float32) + .45 * heat_rgb.astype(np.float32)
        overlay = Image.fromarray(np.clip(blend, 0, 255).astype(np.uint8))
        for j,panel in enumerate((image,detected,overlay)):
            panel.thumbnail((352,195))
            canvas.paste(panel,(j*360+(360-panel.width)//2,i*236))
        draw.text((5,i*236+198),f"GT {stats['label']}",fill="black")
        draw.text((365,i*236+198),f"Detector {stats['s0']:.4f}   M0 {int(stats['base'])}",fill="black")
        draw.text((725,i*236+198),f"Module {stats['score']:.3f}   Joint {int(stats['prediction'])}",fill="black")
        info.append({"image":key,**stats})
    canvas.save(dest/"figure3.png")
    write(dest/"figure3.json",{"ceiling":ceiling,"examples":info})

