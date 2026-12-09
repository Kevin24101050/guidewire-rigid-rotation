"""Parallel cyclic reduction of the identical SPD block-chain equations."""
import warp as wp
wp.set_module_options({"enable_backward":False})
from .chain_gpu_kernels import M6,V6,chol6,solve_chol

@wp.func
def solve_matrix(L:M6,B:M6):
    out=M6(wp.float64(0.))
    for c in range(6):
        b=V6(wp.float64(0.))
        for r in range(6):b[r]=B[r,c]
        x=solve_chol(L,b)
        for r in range(6):out[r,c]=x[r]
    return out

@wp.kernel
def reduce_level(n:int,level:int,stride:int,B:wp.array(dtype=M6),U:wp.array(dtype=M6),rhs:wp.array(dtype=V6)):
    i=wp.tid()*2*stride
    if i<n:
        base=level*n;dest=(level+1)*n;D=B[base+i];f=rhs[base+i];nextU=M6(wp.float64(0.))
        left=i-stride;right=i+stride
        if left>=0:
            L=chol6(B[base+left]);A=wp.transpose(U[base+left])
            T=wp.transpose(solve_matrix(L,U[base+left]))
            D-=T*U[base+left];f-=T*rhs[base+left]
        if right<n:
            L=chol6(B[base+right]);A=U[base+i]
            T=wp.transpose(solve_matrix(L,wp.transpose(A)))
            D-=T*wp.transpose(A);f-=T*rhs[base+right]
            if right+stride<n:nextU=-T*U[base+right]
        B[dest+i]=(D+wp.transpose(D))*wp.float64(.5);U[dest+i]=nextU;rhs[dest+i]=f

@wp.kernel
def solve_root(n:int,level:int,B:wp.array(dtype=M6),rhs:wp.array(dtype=V6),answer:wp.array(dtype=V6)):
    answer[0]=solve_chol(chol6(B[level*n]),rhs[level*n])

@wp.kernel
def back_level(n:int,level:int,stride:int,B:wp.array(dtype=M6),U:wp.array(dtype=M6),rhs:wp.array(dtype=V6),answer:wp.array(dtype=V6),failure:wp.array(dtype=int)):
    i=(2*wp.tid()+1)*stride
    if i<n:
        base=level*n;f=rhs[base+i]
        if i>=stride:f-=wp.transpose(U[base+i-stride])*answer[i-stride]
        if i+stride<n:f-=U[base+i]*answer[i+stride]
        x=solve_chol(chol6(B[base+i]),f);answer[i]=x
        for k in range(6):
            if not wp.isfinite(x[k]):failure[0]=1

class Reduction:
    def __init__(self,n,device):
        self.n=n;self.levels=(n-1).bit_length();self.device=device
        total=(self.levels+1)*n
        self.B=wp.empty(total,dtype=M6,device=device);self.U=wp.empty_like(self.B)
        self.rhs=wp.empty(total,dtype=V6,device=device)

    def solve(self,B,U,rhs,answer,failure):
        n=self.n;wp.copy(self.B,B,count=n);wp.copy(self.U,U,count=n);wp.copy(self.rhs,rhs,count=n)
        for l in range(self.levels):
            stride=1<<l;count=(n+2*stride-1)//(2*stride)
            wp.launch(reduce_level,dim=count,inputs=[n,l,stride,self.B,self.U,self.rhs],device=self.device,block_dim=32)
        wp.launch(solve_root,dim=1,inputs=[n,self.levels,self.B,self.rhs,answer],device=self.device,block_dim=32)
        for l in reversed(range(self.levels)):
            stride=1<<l;count=(n+2*stride-1)//(2*stride)
            wp.launch(back_level,dim=count,inputs=[n,l,stride,self.B,self.U,self.rhs,answer,failure],device=self.device,block_dim=32)
