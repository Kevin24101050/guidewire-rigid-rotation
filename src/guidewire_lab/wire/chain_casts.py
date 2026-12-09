"""Batch scalar-component casts; preserve exact float32-to-float64 conversion."""
import warp as wp
wp.set_module_options({'enable_backward':False})
@wp.struct
class CastPair:
 source:wp.array(dtype=wp.float32)
 target:wp.array(dtype=wp.float64)
@wp.kernel
def cast_batch(pairs:wp.array(dtype=CastPair)):
 j,i=wp.tid()
 pair=pairs[j]
 if i<pair.source.shape[0]:pair.target[i]=wp.float64(pair.source[i])
def prepare(pending,device):
 pairs=[];maximum=0
 for source,target in pending:
  count=source.size*(source.dtype._length_ if hasattr(source.dtype,'_length_') else 1)
  pair=CastPair()
  pair.source=wp.array(ptr=source.ptr,shape=count,dtype=wp.float32,device=device,copy=False)
  pair.target=wp.array(ptr=target.ptr,shape=count,dtype=wp.float64,device=device,copy=False)
  pairs.append(pair);maximum=max(maximum,count)
 return wp.array(pairs,dtype=CastPair,device=device),(len(pairs),maximum)
