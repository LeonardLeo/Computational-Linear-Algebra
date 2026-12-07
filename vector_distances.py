"""Memory-bounded numerical distances and deterministic nearest-neighbour queries."""
import numpy as np

def _matrix(x):
    x=np.asarray(x,dtype=np.float64)
    if x.ndim!=2 or not x.shape[0] or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty, finite two-dimensional matrix.")
    return x

def distance_blocks(x,y=None,*,metric="euclidean",block_size=128):
    """Yield (row slice, distance block) without allocating the full result."""
    x=_matrix(x); y=x if y is None else _matrix(y)
    if x.shape[1]!=y.shape[1]:raise ValueError("Feature counts differ")
    if not isinstance(block_size,int) or block_size<1:raise ValueError("Positive integer block size required")
    if metric not in {"euclidean","manhattan","cosine"}:raise ValueError("Unsupported metric")
    if metric=="cosine":
        xn=np.linalg.norm(x,axis=1);yn=np.linalg.norm(y,axis=1)
        if (xn==0).any() or (yn==0).any():raise ValueError("Cosine distance is undefined for zero vectors")
        x=x/xn[:,None];y=y/yn[:,None]
    for start in range(0,len(x),block_size):
        stop=min(start+block_size,len(x));a=x[start:stop]
        if metric=="cosine":d=np.clip(1-a@y.T,0,2)
        else:
            # Accumulate one feature at a time: no B × N × D temporary.
            d=np.zeros((len(a),len(y)),dtype=float)
            for j in range(x.shape[1]):
                delta=a[:,j,None]-y[None,:,j]
                d+=delta**2 if metric=="euclidean" else abs(delta)
            if metric=="euclidean":np.sqrt(d,out=d)
        if not np.isfinite(d).all():raise ValueError("Distance overflow; rescale inputs.")
        yield slice(start,stop),d

def pairwise(x,y=None,*,metric="euclidean",block_size=128,max_output_bytes=256*1024**2):
    x=_matrix(x);y=x if y is None else _matrix(y)
    if len(x)*len(y)*8>max_output_bytes:raise MemoryError("Use distance_blocks or nearest instead.")
    return np.concatenate([d for _,d in distance_blocks(x,y,metric=metric,block_size=block_size)],axis=0)

def nearest(x,y=None,*,k=1,metric="euclidean",block_size=128):
    """Return sorted distances and indices; self-query excludes the same row, ties by index."""
    x=_matrix(x);self_query=y is None;y=x if self_query else _matrix(y)
    if not isinstance(k,int) or not 1<=k<=len(y)-int(self_query):raise ValueError("Invalid k")
    distances=np.empty((len(x),k));indices=np.empty((len(x),k),dtype=int)
    for sl,d in distance_blocks(x,y,metric=metric,block_size=block_size):
        if self_query:d[np.arange(len(d)),np.arange(sl.start,sl.stop)]=np.inf
        order=np.argsort(d,axis=1,kind="stable")[:,:k]
        indices[sl]=order;distances[sl]=np.take_along_axis(d,order,axis=1)
    return distances,indices
