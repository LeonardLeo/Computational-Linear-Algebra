"""Exact floating-point distance calculations with bounded distance tiles."""
import operator
import numpy as np

METRICS={"euclidean","manhattan","cosine"}

def _matrix(x):
    x=np.asarray(x,dtype=np.float64)
    if x.ndim!=2 or not x.shape[0] or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty, finite two-dimensional matrix.")
    return x

def _positive(value,name):
    if isinstance(value,(bool,np.bool_)):
        raise ValueError(f"{name} must be a positive integer")
    try: value=operator.index(value)
    except TypeError: raise ValueError(f"{name} must be a positive integer") from None
    if value<1: raise ValueError(f"{name} must be a positive integer")
    return value

def _unit(x):
    # Scale before computing norms: finite values near either float64 extreme
    # must not turn into zero or infinity merely during normalisation.
    scale=np.max(np.abs(x),axis=1)
    if np.any(scale==0): raise ValueError("Cosine distance is undefined for zero vectors")
    z=x/scale[:,None]
    return z/np.linalg.norm(z,axis=1)[:,None]

def _prepare(x,y,metric):
    if metric not in METRICS: raise ValueError("Unsupported metric")
    x=_matrix(x); self_query=y is None; y=x if self_query else _matrix(y)
    if x.shape[1]!=y.shape[1]: raise ValueError("Feature counts differ")
    if metric=="cosine":
        x=_unit(x);y=x if self_query else _unit(y)
    return x,y,self_query

def _kernel(a,b,metric):
    if metric=="cosine":
        d=a@b.T
        np.subtract(1,d,out=d);np.clip(d,0,2,out=d)
    else:
        d=np.zeros((len(a),len(b)),dtype=np.float64)
        with np.errstate(over="ignore",under="ignore"):
            for j in range(a.shape[1]):
                delta=a[:,j,None]-b[None,:,j]
                if metric=="euclidean":
                    # hypot avoids squaring overflow and underflow.
                    np.hypot(d,delta,out=d)
                else:
                    np.abs(delta,out=delta);np.add(d,delta,out=d)
    if not np.isfinite(d).all(): raise ValueError("Distance overflow; rescale inputs.")
    return d

def _tile(x,y,rs,cs,metric,self_query):
    d=_kernel(x[rs],y[cs],metric)
    if self_query:
        start=max(rs.start,cs.start);stop=min(rs.stop,cs.stop)
        diagonal=np.arange(start,stop)
        d[diagonal-rs.start,diagonal-cs.start]=0
    return d

def distance_tiles(x,y=None,*,metric="euclidean",block_size=128,reference_block_size=256):
    """Yield (query slice, reference slice, distances) in row-major tile order."""
    x,y,self_query=_prepare(x,y,metric)
    b=_positive(block_size,"block_size");c=_positive(reference_block_size,"reference_block_size")
    for i in range(0,len(x),b):
        rs=slice(i,min(i+b,len(x)))
        for j in range(0,len(y),c):
            cs=slice(j,min(j+c,len(y)))
            yield rs,cs,_tile(x,y,rs,cs,metric,self_query)

def distance_blocks(x,y=None,*,metric="euclidean",block_size=128):
    """Yield complete reference rows; use distance_tiles to bound both axes."""
    x,y,self_query=_prepare(x,y,metric)
    b=_positive(block_size,"block_size");cs=slice(0,len(y))
    for i in range(0,len(x),b):
        rs=slice(i,min(i+b,len(x)))
        yield rs,_tile(x,y,rs,cs,metric,self_query)

def pairwise(x,y=None,*,metric="euclidean",block_size=128,max_output_bytes=256*1024**2,reference_block_size=256):
    x,y,self_query=_prepare(x,y,metric)
    b=_positive(block_size,"block_size");c=_positive(reference_block_size,"reference_block_size")
    limit=_positive(max_output_bytes,"max_output_bytes")
    if len(x)*len(y)*8>limit: raise MemoryError("Use distance_tiles or nearest instead.")
    # Preallocate rather than hold every row block and concatenate a second copy.
    result=np.empty((len(x),len(y)),dtype=np.float64)
    for i in range(0,len(x),b):
        rs=slice(i,min(i+b,len(x)))
        for j in range(0,len(y),c):
            cs=slice(j,min(j+c,len(y)))
            result[rs,cs]=_tile(x,y,rs,cs,metric,self_query)
    return result

def nearest(x,y=None,*,k=1,metric="euclidean",block_size=128,reference_block_size=256):
    """Exhaustive tiled search, sorted by computed distance then reference index."""
    x,y,self_query=_prepare(x,y,metric)
    k=_positive(k,"k")
    if k>len(y)-int(self_query): raise ValueError("Invalid k")
    b=_positive(block_size,"block_size");c=_positive(reference_block_size,"reference_block_size")
    distances=np.empty((len(x),k));indices=np.empty((len(x),k),dtype=np.int64)
    for i in range(0,len(x),b):
        rs=slice(i,min(i+b,len(x))); rows=rs.stop-rs.start
        best_d=np.empty((rows,0));best_i=np.empty((rows,0),dtype=np.int64)
        for j in range(0,len(y),c):
            cs=slice(j,min(j+c,len(y)))
            d=_tile(x,y,rs,cs,metric,self_query)
            if self_query:
                diagonal=np.arange(max(rs.start,cs.start),min(rs.stop,cs.stop))
                d[diagonal-rs.start,diagonal-cs.start]=np.inf
            # Retain only the best k candidates from the tiles visited so far.
            # Reference indices provide a deterministic tie breaker, including
            # equal distances on opposite sides of a tile boundary.
            ids=np.broadcast_to(np.arange(cs.start,cs.stop,dtype=np.int64),d.shape)
            combined_d=np.concatenate((best_d,d),axis=1)
            combined_i=np.concatenate((best_i,ids),axis=1)
            order=np.lexsort((combined_i,combined_d),axis=1)[:,:k]
            best_d=np.take_along_axis(combined_d,order,axis=1)
            best_i=np.take_along_axis(combined_i,order,axis=1)
        distances[rs]=best_d;indices[rs]=best_i
    return distances,indices
