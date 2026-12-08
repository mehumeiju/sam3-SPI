"""Binary original-pixel overlap and boundary metrics."""
import numpy as np

def binary_pair(prediction, target):
    a=np.asarray(prediction,dtype=bool);b=np.asarray(target,dtype=bool)
    if a.ndim!=2 or a.shape!=b.shape:raise ValueError('Masks must be matching2D arrays')
    return a,b

def boundary(mask):
    import cv2
    m=np.asarray(mask,dtype=np.uint8)
    return m.astype(bool) & ~cv2.erode(m,np.ones((3,3),np.uint8),iterations=1).astype(bool)

def bf1(prediction,target,tolerance=4):
    import cv2
    p,g=binary_pair(prediction,target);p,g=boundary(p),boundary(g)
    if not p.any() or not g.any():return 0.0
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*tolerance+1,2*tolerance+1))
    near_g=cv2.dilate(g.astype(np.uint8),kernel,iterations=1).astype(bool)
    near_p=cv2.dilate(p.astype(np.uint8),kernel,iterations=1).astype(bool)
    precision=float((p&near_g).sum())/float(p.sum());recall=float((g&near_p).sum())/float(g.sum())
    return 2*precision*recall/(precision+recall) if precision+recall else 0.0

def hd95(prediction,target):
    from scipy.ndimage import binary_erosion,distance_transform_edt,generate_binary_structure
    p,g=binary_pair(prediction,target)
    if not p.any() and not g.any():return 0.0
    if not p.any() or not g.any():return float(np.hypot(p.shape[0]-1,p.shape[1]-1))
    stencil=generate_binary_structure(2,1)
    ps=p & ~binary_erosion(p,structure=stencil,border_value=0)
    gs=g & ~binary_erosion(g,structure=stencil,border_value=0)
    distances=np.concatenate([distance_transform_edt(~gs)[ps],distance_transform_edt(~ps)[gs]])
    return float(np.percentile(distances,95,method='linear'))

def score_masks(prediction,target):
    p,g=binary_pair(prediction,target);intersection=int((p&g).sum());union=int((p|g).sum());total=int(p.sum()+g.sum())
    return {'Dice':2*intersection/total if total else 0.0,'IoU':intersection/union if union else 0.0,
            'BF1':bf1(p,g,4),'HD95':hd95(p,g)}
