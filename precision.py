"""GPU inference on a centered right-hand crop. No annotations used here."""
from pathlib import Path
import sys
import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / 'data/wilor'
sys.path[:0] = [str(WEIGHTS/'src'), str(WEIGHTS/'lib')]
from smplx.lbs import lbs
from wilor_mini.models.vit import vit
from wilor_mini.models.refinement_net import RefineNet

class Pose:
    def __init__(self, ckpt_path=None):
        ckpt = Path(ckpt_path) if ckpt_path is not None else WEIGHTS/'wilor_final.ckpt'
        state = torch.load(str(ckpt), weights_only=True,
                           map_location='cpu', mmap=True)['state_dict']
        def group(name):
            return {k[len(name)+1:]:v for k,v in state.items() if k.startswith(name+'.')}
        torch.set_num_threads(4)
        self.net=vit(mano_mean_path=str(WEIGHTS/'mano_mean_params.npz'))
        self.head=RefineNet()
        for mod,name in [(self.net,'backbone'),(self.head,'refine_net')]:
            mod.load_state_dict(group(name), strict=True, assign=True)
            mod.eval().half().cuda()
        self.mesh={k:v.cuda() for k,v in group('mano').items()}
        self.mean=torch.tensor([.485,.456,.406],device='cuda')
        self.std=torch.tensor([.229,.224,.225],device='cuda')

    def decode(self, params):
        m=self.mesh
        pose=torch.cat([params['global_orient'],params['hand_pose']],1).float()
        v,j=lbs(params['betas'].float(),pose,m['v_template'],m['shapedirs'],
                m['posedirs'],m['J_regressor'],m['parents'],m['lbs_weights'],pose2rot=False)
        tips=v[:,m['extra_joints_idxs']]
        return v,torch.cat([j,tips],1)[:,m['joint_map']]

    @torch.inference_mode()
    def forward(self, frames):
        x=torch.as_tensor(np.stack(frames),device='cuda')
        x=((x.flip(-1)/255-self.mean)/self.std).permute(0,3,1,2)
        params,cam,features,maps=self.net(x[:,:,:,32:-32].contiguous().half())
        v,_=self.decode(params)
        focal=cam.new_full((len(frames),2),5000)
        final=self.head(maps,v.half(),cam,features,focal)
        _,j=self.decode(final)
        return (j-j[:,:1]).cpu().numpy()

    def predict_with_residual(self,image,views=5):
        h,w=image.shape[:2]
        crops=[]
        rotations=[]
        for angle in np.arange(views)*360/views:
            affine=cv2.getRotationMatrix2D((w/2,h/2),float(angle),256/max(w,h))
            affine[:,2]+=[128-w/2,128-h/2]
            crops.append(cv2.warpAffine(image,affine,(256,256)))
            rotations.append(affine[:,:2]*max(w,h)/256)
        points=self.forward(crops)
        points[:,:,:2]=points[:,:,:2]@np.array(rotations)
        if views<=1:
            return points[0],0.0
        # Robust consensus across orientations, downweight inconsistent full poses.
        residual=np.linalg.norm(points-np.median(points,axis=0),axis=-1).mean(1)
        fused=np.average(points,axis=0,weights=1/np.maximum(residual,.005))
        return fused,float(np.median(residual))

    def predict(self,image,views=5):
        fused,_=self.predict_with_residual(image,views=views)
        return fused

def calibrate(p,scale):
    """FreiHAND provides middle-finger MCP to PIP length as an input, in metres."""
    return p*float(scale)/np.linalg.norm(p[9]-p[10])

