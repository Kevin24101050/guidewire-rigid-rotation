"""Cooperative FP64 block reduction; same SPD equations as scalar reduction."""
import warp as wp
from .chain_gpu_cr import Reduction as ScalarReduction,solve_root,back_level
wp.set_module_options({'enable_backward':False,'enable_mathdx_solver':False})
@wp.kernel
def reduce_tiled(n:int,level:int,stride:int,B:wp.array2d(dtype=wp.float64),U:wp.array2d(dtype=wp.float64),rhs:wp.array2d(dtype=wp.float64)):
 i=wp.tid()*2*stride
 if i<n:
  base=level*n;dest=(level+1)*n
  D=wp.tile_load(B,shape=(6,6),offset=((base+i)*6,0))
  f=wp.tile_load(rhs,shape=(6,1),offset=((base+i)*6,0))
  nextU=wp.tile_zeros(shape=(6,6),dtype=wp.float64)
  left=i-stride;right=i+stride
  if left>=0:
   b=wp.tile_load(B,shape=(6,6),offset=((base+left)*6,0))
   u=wp.tile_load(U,shape=(6,6),offset=((base+left)*6,0))
   r=wp.tile_load(rhs,shape=(6,1),offset=((base+left)*6,0))
   l=wp.tile_cholesky(b)
   t=wp.tile_transpose(wp.tile_cholesky_solve(l,u))
   D=D-wp.tile_matmul(t,u);f=f-wp.tile_matmul(t,r)
  if right<n:
   b_right=wp.tile_load(B,shape=(6,6),offset=((base+right)*6,0))
   a_right=wp.tile_load(U,shape=(6,6),offset=((base+i)*6,0))
   r_right=wp.tile_load(rhs,shape=(6,1),offset=((base+right)*6,0))
   l_right=wp.tile_cholesky(b_right)
   t_right=wp.tile_transpose(wp.tile_cholesky_solve(l_right,wp.tile_transpose(a_right)))
   D=D-wp.tile_matmul(t_right,wp.tile_transpose(a_right));f=f-wp.tile_matmul(t_right,r_right)
   if right+stride<n:
    u_right=wp.tile_load(U,shape=(6,6),offset=((base+right)*6,0))
    nextU=-wp.tile_matmul(t_right,u_right)
  symmetric=(D+wp.tile_transpose(D))*wp.float64(.5)
  wp.tile_store(B,symmetric,offset=((dest+i)*6,0))
  wp.tile_store(U,nextU,offset=((dest+i)*6,0))
  wp.tile_store(rhs,f,offset=((dest+i)*6,0))
@wp.kernel
def back_tiled(n:int,level:int,stride:int,B:wp.array2d(dtype=wp.float64),U:wp.array2d(dtype=wp.float64),rhs:wp.array2d(dtype=wp.float64),answer:wp.array2d(dtype=wp.float64)):
 i=(2*wp.tid()+1)*stride
 if i<n:
  base=level*n
  f=wp.tile_load(rhs,shape=(6,1),offset=((base+i)*6,0))
  if i>=stride:
   ul=wp.tile_load(U,shape=(6,6),offset=((base+i-stride)*6,0))
   xl=wp.tile_load(answer,shape=(6,1),offset=((i-stride)*6,0))
   f=f-wp.tile_matmul(wp.tile_transpose(ul),xl)
  if i+stride<n:
   ur=wp.tile_load(U,shape=(6,6),offset=((base+i)*6,0))
   xr=wp.tile_load(answer,shape=(6,1),offset=((i+stride)*6,0))
   f=f-wp.tile_matmul(ur,xr)
  b=wp.tile_load(B,shape=(6,6),offset=((base+i)*6,0))
  l=wp.tile_cholesky(b)
  x=wp.tile_cholesky_solve(l,f)
  wp.tile_store(answer,x,offset=(i*6,0))
@wp.kernel
def check_answer(answer:wp.array2d(dtype=wp.float64),failure:wp.array(dtype=int)):
 i,j=wp.tid()
 if not wp.isfinite(answer[i,j]):wp.atomic_max(failure,0,1)
class Reduction(ScalarReduction):
 def __init__(self,n,device):
  super().__init__(n,device)
  total=(self.levels+1)*n
  self.bt=wp.array(ptr=self.B.ptr,shape=(total*6,6),dtype=wp.float64,device=device,copy=False)
  self.ut=wp.array(ptr=self.U.ptr,shape=(total*6,6),dtype=wp.float64,device=device,copy=False)
  self.rt=wp.array(ptr=self.rhs.ptr,shape=(total*6,1),dtype=wp.float64,device=device,copy=False)
 def solve(self,B,U,rhs,answer,failure):
  n=self.n
  if not hasattr(self,'at') or self.at.ptr!=answer.ptr:self.at=wp.array(ptr=answer.ptr,shape=(n*6,1),dtype=wp.float64,device=self.device,copy=False)
  wp.copy(self.B,B,count=n);wp.copy(self.U,U,count=n);wp.copy(self.rhs,rhs,count=n)
  for l in range(self.levels):
   stride=1<<l;count=(n+2*stride-1)//(2*stride)
   wp.launch_tiled(reduce_tiled,dim=count,inputs=[n,l,stride,self.bt,self.ut,self.rt],device=self.device,block_dim=32)
  wp.launch(solve_root,dim=1,inputs=[n,self.levels,self.B,self.rhs,answer],device=self.device,block_dim=32)
  for l in reversed(range(self.levels)):
   stride=1<<l;count=(n+2*stride-1)//(2*stride)
   wp.launch_tiled(back_tiled,dim=count,inputs=[n,l,stride,self.bt,self.ut,self.rt,self.at],device=self.device,block_dim=32)
  wp.launch(check_answer,dim=(n*6,1),inputs=[self.at,failure],device=self.device)
