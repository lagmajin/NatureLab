"""Independent 3D fixed-grip benchmark for release by network re-equilibration.
Scalar displacement along loading direction, FCC, flat cleavage interface.
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from snow_cracks import G_ICE, E_ICE


def coupon(notch=6,nx=24,ny=16,nz=4,far=.08):
    h=1e-4
    pos=np.indices((nx,ny,nz)).reshape(3,-1).T
    pos=pos[pos.sum(1)%2==0]
    i,j=cKDTree(pos).query_pairs(1.415,output_type='ndarray').T
    dy=abs(pos[i,1]-pos[j,1])
    crossing=(pos[i,1]+pos[j,1]==ny-1)&(dy==1)
    strip=np.minimum(nx-1, (pos[i,0]+pos[j,0])//2)
    # Unit cell effective stiffness from axial projection and shear.
    k=E_ICE*h*(.45+.55*dy**2/2)
    row=np.arange(len(i))
    B=coo_matrix((np.r_[np.ones_like(i),-np.ones_like(i)],
                  (np.r_[row,row],np.r_[i,j])),shape=(len(i),len(pos))).tocsr()
    free=(pos[:,1]>0)&(pos[:,1]<ny-1)
    u=np.zeros(len(pos))
    u[pos[:,1]==ny-1]=(ny-1)*np.sqrt(2*far*G_ICE*h/E_ICE)
    def solve(length):
        w=k*(~crossing|(strip>=length))
        A=B.T@B.multiply(w[:,None])
        x=u.copy()
        x[free]=spsolve(A[free][:,free],-(A@u)[free])
        f=B@x
        return .5*w*f*f,abs(w*f)
    _,ref=solve(0)
    energy,force=solve(notch)
    history=[]
    for length in range(notch,nx):
        tip=crossing&(strip==length)
        trial,updated=solve(length+1)
        released=energy.sum()-trial.sum()
        fee=G_ICE*h*h*nz
        local=energy[tip].sum()
        history.append((length,force[tip].sum()/ref[tip].sum(),local/fee,released/fee))
        if released<fee:
            break
        energy,force=trial,updated
    return np.array(history)


if __name__=='__main__':
    for length in (0,2,6,10):
        a=coupon(length)
        print('notch, initial tip force ratio, local and relaxed G/Gc',a[0],
              'advances',sum(a[:,3]>=1),'last',a[-1])
