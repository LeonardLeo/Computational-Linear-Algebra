"""Compare numeric results with SciPy and measure controlled benchmark sizes."""
from pathlib import Path
import json,time
import numpy as np,pandas as pd
from scipy.spatial.distance import cdist
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from vector_distances import pairwise,nearest
ROOT=Path(__file__).resolve().parent
def run():
    raw=pd.read_csv(ROOT/"blood_p.csv")
    x=raw[["Age","Weight","Blood fat"]].to_numpy(dtype=float)
    report={"source_rows":len(x),"numeric_columns":3,"source_reference_max_error":{},"benchmarks":[]}
    for m,ref in [("euclidean","euclidean"),("manhattan","cityblock"),("cosine","cosine")]:
        report["source_reference_max_error"][m]=float(np.max(abs(pairwise(x,metric=m)-cdist(x,x,ref))))
    rng=np.random.default_rng(42)
    for n in (100,500,1000,2000):
        a=rng.normal(size=(n,8));times=[]
        for _ in range(3):
            start=time.perf_counter();d=pairwise(a,block_size=64);times.append(time.perf_counter()-start)
        start=time.perf_counter();ref=cdist(a,a);elapsed=time.perf_counter()-start
        error=float(np.max(abs(d-ref)));assert error<1e-10
        dist,idx=nearest(a,k=3,block_size=64)
        np.fill_diagonal(ref,np.inf);expected=np.argsort(ref,axis=1,kind="stable")[:,:3]
        np.testing.assert_array_equal(idx,expected)
        report["benchmarks"].append({"vectors":n,"dimensions":8,"median_seconds":float(np.median(times)),"scipy_seconds_single_run":elapsed,"max_error":error,"full_output_bytes":n*n*8,"distance_block_bytes":min(n,64)*n*8})
    out=ROOT/"results";out.mkdir(exist_ok=True)
    (out/"benchmark.json").write_text(json.dumps(report,indent=2)+"\n")
    fig,ax=plt.subplots(figsize=(8,4.5),constrained_layout=True)
    rows=report["benchmarks"];ax.plot([v["vectors"] for v in rows],[v["full_output_bytes"]/2**20 for v in rows],marker="o",label="Full distance matrix");ax.plot([v["vectors"] for v in rows],[v["distance_block_bytes"]/2**20 for v in rows],marker="o",label="Single distance block")
    ax.set(title="Distance storage grows with vector count",xlabel="Vectors",ylabel="Array storage (MiB)");ax.legend();fig.savefig(out/"distance_storage.png",dpi=160);plt.close(fig)
    print(json.dumps(report,indent=2))
if __name__=="__main__":run()
