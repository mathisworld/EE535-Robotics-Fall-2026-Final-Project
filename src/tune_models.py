import numpy as np


def depth_scores(pred,gt,v,u,factors):
    assert pred.shape==gt.shape and np.all(np.isfinite(pred))
    valid=np.isfinite(gt)&(gt>=2)&(gt<=80)
    err=(pred[valid]-gt[valid]).astype(np.float64)
    far=np.isfinite(gt)&(gt>50)&(gt<65504)
    false=int((far&(pred<=50)).sum())
    axial=gt[:,v,u]
    true_range=axial*factors
    measured=pred[:,v,u]*factors
    rayfar=np.isfinite(axial)&(axial>0)&(axial<65504)&(true_range>50)
    rfalse=int((rayfar&(measured<=50)).sum())
    return dict(depth_mae_m=float(np.abs(err).mean()),depth_rmse_m=float(np.mean(err**2)**.5),
                valid_pixels=len(err),pixel_false_near=false,pixel_far=int(far.sum()),pixel_false_rate=false/max(1,int(far.sum())),
                ray_false_near=rfalse,ray_far=int(rayfar.sum()),ray_false_rate=rfalse/max(1,int(rayfar.sum())))
