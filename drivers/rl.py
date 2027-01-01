"""Engineering reference: fixed visual servo. Gains in rad/s for a normalized image displacement."""
import numpy as np
PARAM=[6.370281934073125, 10.849780202405721, 0.7847877908763385]
class Driver:
 def __init__(self):
  self.params=PARAM
  self.last=0.
 def step(self,rgb):
  p=rgb[[62,64,66,69,71,73]].mean(2)
  mask=p>p.mean(axis=1,keepdims=True)+44
  left=mask.argmax(1);right=159-mask[:,::-1].argmax(1)
  center=np.where(mask.any(1)&(right-left>32),(left+right-159)/160.,0.)
  far=center[:3].mean();near=center[3:].mean()
  a,b,c=self.params
  steer=float(np.clip(a*near+b*far+c*(far-self.last),-3,3))
  self.last=far
  return 8+steer,8-steer
