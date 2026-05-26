import torch
import numpy as np

def iou_metric(predb, yb):
    """
    Calcula el Intersection over Union (IoU) para mitigar el sesgo 
    del desbalance de clases espaciales (hallucinations/falsos positivos).
    """
    preds = predb.argmax(dim=1)
    labels = yb.cuda() if torch.cuda.is_available() else yb
    
    intersection = (preds & labels).float().sum((1, 2))
    union = (preds | labels).float().sum((1, 2))
    
    iou = (intersection + 1e-6) / (union + 1e-6)
    return iou.mean()

def acc_metric(predb, yb):
    preds = predb.argmax(dim=1)
    labels = yb.to(preds.device)
    return (preds == labels).float().mean()
    
def batch_to_img(xb, idx):
    # Recorta solo los primeros 3 canales (RGB) para visualización descartando el NIR
    img = np.array(xb[idx, 0:3])
    return img.transpose((1, 2, 0))

def predb_to_mask(predb, idx):
    p = torch.functional.F.softmax(predb[idx], 0)
    return p.argmax(0).cpu()