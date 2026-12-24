from plate_ballistic import Ballistic as Base, arrays, fit
import numpy as np
class Ballistic(Base):
    def push(self,rays,hit):
        # Linear camera bias per metre above the neutral contact plane.
        if hit is not None:
            self.xy=hit[1][:2]-self.origin[:2]
        x,y=getattr(self,'xy',(0.,0.))
        shear=np.array([.032*np.clip(1+x/.13,0,1),.008,0.])
        z0=self.origin[2]+.020
        adjusted=[(t,j,o-shear*(o[2]-z0),u-shear*u[2]) for t,j,o,u in rays]
        return super().push([(t,j,o,u/np.linalg.norm(u)) for t,j,o,u in adjusted],hit)

