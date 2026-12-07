"""Reproducible reference comparison and tiled-search benchmark."""
from pathlib import Path
import json,time,platform
import numpy as np,pandas as pd,scipy
from scipy.spatial.distance import cdist
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from vector_distances import pairwise,nearest,distance_blocks
ROOT=Path(__file__).resolve().parent
B=64; C=128; K=5

def row_search(x):
    ds=[];ids=[]
    for sl,d in distance_blocks(x,block_size=B):
        d[np.arange(len(d)),np.arange(sl.start,sl.stop)]=np.inf
        order=np.argsort(d,axis=1,kind="stable")[:,:K]
        ds.append(np.take_along_axis(d,order,axis=1));ids.append(order)
    return np.concatenate(ds),np.concatenate(ids)

def reference(x):
    d=cdist(x,x);np.fill_diagonal(d,np.inf)
    idx=np.argsort(d,axis=1,kind="stable")[:,:K]
    return np.take_along_axis(d,idx,axis=1),idx

def timed(fn,x):
    # Warmup, followed by three independent timed calls.
    fn(x);times=[]
    for _ in range(3):
        start=time.perf_counter();result=fn(x);times.append(time.perf_counter()-start)
    return result,float(np.median(times))

def render(report,out):
    rows=report["benchmarks"];n=[r["vectors"] for r in rows]
    ink="#dce9f3";muted="#a2b4c5";cyan="#62d4ed";amber="#ffba69";bg="#101b29";panel="#162638"
    fig=plt.figure(figsize=(13,8),facecolor=bg)
    fig.text(.07,.94,"NUMERICAL COMPUTING  /  EXACT NEIGHBOUR SEARCH",fontsize=12,color=cyan,weight="bold")
    fig.text(.07,.87,"Exact search with bounded distance tiles",fontsize=26,color=ink,weight="bold")
    fig.text(.07,.82,"Float64 | 8 features | k = 5 | exhaustive search | median of three timed runs",fontsize=11,color=muted)
    def axes(bounds,title):
        ax=fig.add_axes(bounds,facecolor=panel)
        ax.set_title(title,loc="left",color=ink,fontsize=13,weight="bold",pad=12)
        ax.tick_params(colors=muted,labelsize=9);ax.xaxis.label.set_color(ink);ax.yaxis.label.set_color(ink)
        ax.spines[["top","right"]].set_visible(False)
        ax.spines[["bottom","left"]].set_color("#405469")
        ax.grid(alpha=.12,color=ink);ax.set_axisbelow(True)
        return ax
    ax=axes([.09,.24,.38,.48],"01  Distance-array storage")
    for key,label,color,marker in [("full_output_bytes","Full matrix",muted,"o"),("row_block_bytes","64-row block",amber,"s"),("tile_bytes","64 × 128 tile",cyan,"D")]:
        ax.plot(n,[r[key]/1024 for r in rows],marker=marker,label=label,color=color,lw=2)
    ax.set(xscale="log",yscale="log",xlabel="Vectors",ylabel="Array size (KiB)")
    ax.set_xticks(n,n);ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.legend(frameon=False,labelcolor=ink,fontsize=9,loc="upper left")
    ax.annotate("64 KiB per tile",xy=(n[-1],rows[-1]["tile_bytes"]/1024),xytext=(-12,12),textcoords="offset points",ha="right",color=cyan,fontsize=10)
    ax2=axes([.60,.24,.33,.48],"02  Measured search time")
    for key,label,color,marker in [("tiled_seconds","Tiled search",cyan,"D"),("row_seconds","Row-only search",amber,"s"),("scipy_seconds","SciPy + stable sort",muted,"o")]:
        ax2.plot(n,[r[key]*1000 for r in rows],marker=marker,label=label,color=color,lw=2)
    ax2.set(xscale="log",yscale="log",xlabel="Vectors",ylabel="Median elapsed time (ms)")
    ax2.set_xticks(n,n);ax2.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax2.legend(frameon=False,labelcolor=ink,fontsize=9,loc="upper left")
    fig.text(.07,.10,"Storage covers one distance array only, not candidate arrays, outputs or process peak memory.",color=muted,fontsize=10)
    fig.text(.07,.065,"Timing is runner-specific. All reference indices and distances are checked before reporting.",color=muted,fontsize=10)
    fig.savefig(out/"tiled_benchmark.png",dpi=160,facecolor=bg);plt.close(fig)

def run():
    raw=pd.read_csv(ROOT/"blood_p.csv")
    x=raw[["Age","Weight","Blood fat"]].to_numpy(dtype=float)
    report={"source_rows":len(x),"source_reference_max_error":{},"benchmarks":[],
        "environment":{"python":platform.python_version(),"numpy":np.__version__,"scipy":scipy.__version__,"machine":platform.machine()},
        "query_block":B,"reference_block":C,"k":K}
    for metric,ref in [("euclidean","euclidean"),("manhattan","cityblock"),("cosine","cosine")]:
        actual=pairwise(x,metric=metric);expected=cdist(x,x,ref)
        np.testing.assert_allclose(actual,expected,atol=1e-12)
        report["source_reference_max_error"][metric]=float(np.max(abs(actual-expected)))
    rng=np.random.default_rng(42)
    for n in (256,1024,2048,4096):
        a=rng.normal(size=(n,8))
        tiled,ts=timed(lambda x:nearest(x,k=K,block_size=B,reference_block_size=C),a)
        row,rs=timed(row_search,a);ref,ss=timed(reference,a)
        for got in (tiled,row):
            np.testing.assert_array_equal(got[1],ref[1])
            np.testing.assert_allclose(got[0],ref[0],rtol=1e-12,atol=1e-12)
        report["benchmarks"].append({"vectors":n,"dimensions":8,"tiled_seconds":ts,"row_seconds":rs,"scipy_seconds":ss,
            "max_error":float(np.max(abs(tiled[0]-ref[0]))),"full_output_bytes":n*n*8,
            "row_block_bytes":min(n,B)*n*8,"tile_bytes":min(n,B)*min(n,C)*8,
            "neighbour_output_bytes":n*K*16})
    out=ROOT/"results";out.mkdir(exist_ok=True)
    (out/"benchmark.json").write_text(json.dumps(report,indent=2)+"\n")
    print("BENCHMARK_SUMMARY "+json.dumps(report),flush=True)
    render(report,out)
if __name__=="__main__":run()
