"""Generate the four Chapter 10 figures and the verified numerical evidence.

Only execute lab-definition cells of the reviewed, local Lab 06 notebook.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import to_rgb
import nbformat
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/lab06-multi-head-attention-from-scratch.ipynb"
FIGURES = ROOT / "assets/figures/ch10"
RESULTS = ROOT / "reports/lab06-intermediate-results.json"
NAMES = (
    "ch10-01-single-vs-multi-head-aggregation.png",
    "ch10-02-head-splitting-tensor-layout.png",
    "ch10-03-parallel-head-attention-heatmaps.png",
    "ch10-04-head-concatenation-output-projection.png",
)
INK, SLATE, GRID = "#0F172A", "#64748B", "#E2E8F0"
BLUE, GOLD, GREEN, PURPLE, TEAL = "#2563EB", "#D97706", "#059669", "#7C3AED", "#0D9488"
HEADS = (BLUE, GOLD)
STYLE = {"font.family": "sans-serif", "font.sans-serif": ["Inter", "DejaVu Sans"],
         "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": GRID,
         "xtick.color": SLATE, "ytick.color": SLATE, "mathtext.fontset": "dejavusans",
         "savefig.bbox": None, "figure.autolayout": False, "figure.constrained_layout.use": False}


def load_lab():
    book = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(book)
    lab = {}
    for cell in book.cells:
        if cell.cell_type == "code" and "lab-definition" in cell.metadata.get("tags", []):
            exec(compile(cell.source, f"{NOTEBOOK.name}:{cell.id}", "exec"), lab)
    return lab


def measured(lab):
    """Run the same forward pass as the notebook. Fail before exporting bad data."""
    tokens, x, blocks, wo = lab["canonical_inputs"]()
    args = lab["canonical_batch"]()
    batch, wq, wk, wv, _, h = args
    packed = dict(W_Q=wq, W_K=wk, W_V=wv)
    mha, check = lab["multi_head_self_attention"], lab["check"]
    t = mha(*args)
    audit = lab["shape_audit"](args, t)
    if len(audit) != 20 or any(item["status"] != "PASS" for item in audit.values()):
        raise AssertionError(audit)

    def error(a, b, atol=lab["FULL"]):
        check(a, b, atol=atol, rtol=0)
        return float(np.max(np.abs(np.subtract(a, b))))

    matrices = dict(**packed, **{key: t[key][0] for key in ("Q_packed", "C", "Y")})
    for name in ("Q", "K", "V", "S", "L", "A", "Z"):
        for r in range(h):
            matrices[f"{name}{r+1}"] = t["Z_heads" if name == "Z" else name][0, r]
    references = {}
    for name, expected in lab["chapter_references"]().items():
        tol = lab["tolerance"](name)
        actual = matrices[name]
        references[name] = dict(expected=expected, actual=actual, atol=tol, rtol=0,
                                max_abs_error=error(actual, expected, tol), status="PASS")

    packing = {}
    layout = {}
    for name, weights in blocks.items():
        field = name[-1] + "_packed"
        separate = np.concatenate([batch @ w for w in weights], axis=-1)
        packing[field] = error(t[field], separate)
        layout[field] = lab["layout_check"](t[field], h)
    sentinel = np.arange(24).reshape(2, 3, 4)
    layout["sentinel"] = lab["layout_check"](sentinel, h)
    layout["tracked"] = [t["Q_packed"][0,2,2], t["Q_reshaped"][0,2,1,0], t["Q"][0,1,2,0]]
    check(layout["tracked"], [.6]*3, atol=0)
    if layout["sentinel"]["direct_reshape_mismatches"] != 16:
        raise AssertionError("Sentinel failed to distinguish layouts")

    bilinear = []
    for r in range(h):
        m = blocks["W_Q"][r] @ blocks["W_K"][r].T
        bilinear.append(dict(M=m, rank=np.linalg.matrix_rank(m),
                             max_abs_error=error(x @ m @ x.T, t["S"][0,r])))
    altered = batch.copy()
    altered[1] += .5
    alt = mha(altered, *args[1:])
    unchanged = {key: error(alt[key][0], t[key][0]) for key in t}
    change = float(np.max(np.abs(alt["Y"][1]-t["Y"][1])))
    if change == 0:
        raise AssertionError("Intervention did not affect sample 2")
    reverse = dict(Y=error(t["Y"][1], t["Y"][0,::-1]),
                   A=error(t["A"][1], t["A"][0,:,::-1,::-1]))
    swapped = mha(*lab["reorder_heads"](args, [1,0]))
    order = {key: error(swapped[key], t[key][:,::-1]) for key in ("A","Z_heads")}
    order["Y"] = error(swapped["Y"], t["Y"])

    one = mha(*args[:-1], 1)
    single = lab["scaled_dot_product_attention"](batch @ wq, batch @ wk, batch @ wv)
    single_error = error(one["Y"], single["Z_heads"] @ wo)
    contributions = lab["head_contributions"](t["Z_heads"], wo)
    decomposition = error(t["Y"], contributions.sum(axis=1))
    ablation = {}
    for r in range(h):
        edited = lab["ablate_head"](t["Z_heads"], r)
        new = lab["merge_heads"](edited) @ wo
        delta = new - t["Y"]
        ablation[f"head_{r+1}"] = dict(Y_ablated=new, delta=delta,
                                       l2_per_query=np.linalg.norm(delta, axis=-1),
                                       max_abs_error=error(delta, -contributions[:,r]))
    counts = lab["count_mha_parameters"]
    fixed = [1,2,4,8,16]
    params = dict(without_bias=counts(4,2,2,2), with_bias=counts(4,2,2,2,True),
                  actual_elements=sum(w.size for w in args[1:5]), heads=fixed,
                  fixed_total_512=[counts(512,r,512//r,512//r)["total"] for r in fixed],
                  fixed_per_head_64=[counts(512,r,64,64)["total"] for r in fixed],
                  unequal=counts(6,2,2,3))
    check([params["without_bias"]["qkv"], wo.size, params["actual_elements"],
           params["without_bias"]["total"], params["with_bias"]["total"]], [48,16,64,64,80], atol=0)
    check(params["fixed_total_512"], [1048576]*5, atol=0)
    check(params["fixed_per_head_64"], np.array(fixed)*131072, atol=0)
    storage = lab["estimate_attention_storage"]
    example = storage(2,512,8,"float32")
    check([example[k] for k in ("elements","bytes","MiB")], [4194304,16777216,16], atol=0)
    comparison = dict(canonical=lab["compare_paths"](args),
                      unequal=lab["compare_paths"](lab["unequal_case"](),randomized=True))
    values, distributions, shared, separate = lab["fixed_values_example"]()
    check(shared, [[8,2],[2,8]])
    check(separate, [8,8])
    return dict(configuration=dict(B=2,n=3,d_model=4,h=h,d_k=2,d_v=2,dtype=str(t["Y"].dtype),
                                   seed=42, bias=False, mask=False, positional_encoding=False),
                tokens=tokens, X=x, X_batch=batch, independent_projection_weights=blocks,
                packed_projection_weights=packed, W_O=wo, **t, shape_audit=audit,
                parameter_counts=params, attention_storage_estimates=dict(
                    canonical=storage(2,3,2,"float64"), B2_h8_n512=example),
                packed_projection_equivalence=packing, reference_implementation_comparison=comparison,
                batch_independence=dict(sample_1_errors=unchanged, sample_2_Y_change=change, offset=.5),
                permutation_equivariance=reverse, head_reordering=order, head_ablation=ablation,
                round_trip_layout_verification=layout, bilinear=bilinear,
                fixed_values=dict(values=values, distributions=distributions, shared=shared, separate=separate),
                validation=dict(matrices=references, source_sum_max_error=error(t["A"].sum(axis=-1), 1.),
                                single_head_max_error=single_error, decomposition_max_error=decomposition,
                                numerical_checks="PASS"))


def as_json(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(type(obj).__name__)


def tint(color, amount=.08):
    return 1 - (1 - np.array(to_rgb(color))) * amount


def label(ax, x, y, s, size=12, color=INK, bold=False, align="left", **kw):
    return ax.text(x, y, s, fontsize=size, color=color, ha=align, va="center",
                   weight="bold" if bold else "normal", **kw)


def rule(ax, x, y, end, color=GRID, width=1):
    ax.plot([x,end], [y,y], lw=width, color=color, solid_capstyle="butt")


def page(num, heading, title, foot):
    fig = plt.figure(figsize=(16,9), dpi=300, facecolor="white")
    ax = fig.add_axes([0,0,1,1], xlim=(0,16), ylim=(9,0))
    ax.axis("off")
    label(ax,.55,.40,f"FIGURE 10-{num}    /    {heading.upper()}",11,BLUE,True)
    label(ax,15.45,.40,"ANATOMY OF SELF-ATTENTION     /     LAB 06",10,SLATE,True,"right")
    label(ax,.52,.98,title,25,INK,True)
    rule(ax,.55,1.44,15.45)
    rule(ax,.55,8.23,15.45)
    label(ax,.55,8.59,foot,12,SLATE)
    return fig, ax


def matrix(ax, name, data, x, y, cw, rh, color, decimals, *, row=None, cell=None,
           split=False, size=13, rows=None, separate_rows=False):
    """Draw an array in reading order. GIDs allow verification of every printed cell."""
    m,n = data.shape
    for i,j in np.ndindex(data.shape):
        selected = (i,j) == cell
        role = HEADS[j//2] if split else color
        pad = .033 if separate_rows else .009
        ax.add_patch(Rectangle((x+j*cw+.01,y+i*rh+pad),cw-.02,rh-2*pad,
                               fc=PURPLE if selected else tint(role,.17 if i==row else .075),
                               ec="none"))
        text = f"{data[i,j]:.{decimals}f}".replace("-", "−")
        label(ax,x+(j+.5)*cw,y+(i+.5)*rh,text,size,"white" if selected else INK,
              selected or i==row,"center",gid=f"{name}.{i}.{j}")
    if row is not None:
        ax.add_patch(Rectangle((x,y+row*rh),n*cw,rh,fc="none",ec=color,lw=1.6))
    if rows is not None:
        for i, token in enumerate(rows):
            label(ax,x-.12,y+(i+.5)*rh,token,11,INK if i==row else SLATE,i==row,"right")
    if split:
        for r, hue in enumerate(HEADS):
            rule(ax,x+2*r*cw,y,x+2*(r+1)*cw,hue,2.2)


def arrow(ax, x1, x2, y, color=SLATE):
    ax.annotate("", xy=(x2,y), xytext=(x1,y),
                arrowprops=dict(arrowstyle="-|>", lw=1.7, color=color, mutation_scale=14))


def vec(v):
    return "[" + ", ".join(f"{z:g}" for z in v) + "]"


def aggregation(data, lab):
    fig, ax = page(1, "Aggregation", "One Attention Distribution vs. Multiple Distributions",
                   "Illustrative comparison under fixed Value representations; not a general expressivity theorem.")
    f = data["fixed_values"]
    v, a, shared, separate = (f[key] for key in ("values","distributions","shared","separate"))
    ax.plot([8,8],[1.82,7.9],color=GRID,lw=1)
    for side, left in enumerate((.55,8.34)):
        accent = TEAL if side else PURPLE
        title = "B    Two independent heads" if side else "A    Single head"
        label(ax,left,1.92,title,17,accent,True)
        note = ("Each scalar feature has its own source weights." if side else
                "Both features use the same source weights.")
        label(ax,left,2.37,note,12)
        plot = fig.add_axes([(left+.40)/16,1.58/9,3.68/16,3.68/9])
        plot.set(xlim=(-.4,10.8),ylim=(-.4,10.8),aspect="equal",xticks=range(0,11,2),yticks=range(0,11,2))
        plot.grid(color=GRID, lw=.75)
        plot.set_axisbelow(True)
        plot.tick_params(length=0, labelsize=10, pad=5)
        plot.set_xlabel(r"$z_1$", fontsize=14)
        plot.set_ylabel(r"$z_2$", fontsize=14, rotation=0, labelpad=10)
        plot.plot(*v.T,color=SLATE if side else PURPLE,lw=2.1,ls="--" if side else "-",
                  marker="o",ms=6, label="fixed hull")
        plot.text(3.9,4.65,r"$z_1 + z_2 = 10$",rotation=-45,ha="center",va="center",
                  color=SLATE if side else PURPLE,fontsize=11)
        points = separate[None,:] if side else shared
        for j, z in enumerate(points):
            plot.scatter(*z,color=accent,s=111,zorder=4,ec="white",lw=1.7)
            plot.annotate(vec(z),z,xytext=(0,13) if side else (10,10),
                          textcoords="offset points",ha="center" if side else "left",
                          fontsize=12,color=accent,weight="bold")
        if side:
            plot.plot([0,separate[0],separate[0]], [separate[1],separate[1],0],":",lw=1.3,color=TEAL)
        x = left+4.43
        if not side:
            label(ax,left,2.91,"Fixed Values      " + "       ".join(
                rf"$v_{i+1} =$ {vec(value)}" for i, value in enumerate(v)),13,GREEN,True)
        else:
            label(ax,left,2.91,"Concat       "+vec(separate)+"     ·     outside the original segment",13,TEAL,True)
        for j in range(2):
            y = 3.95 + 1.88*j
            role = HEADS[j] if side else PURPLE
            label(ax,x,y,("Head " if side else "Case ")+str(j+1),13,role,True)
            rule(ax,x,y+.23,left+6.97,role,1.2)
            if side:
                label(ax,x,y+.53,"Values   "+vec(v[:,j]),12,GREEN)
            label(ax,x,y+(.93 if side else .60),r"$\alpha$   "+vec(a[j]),13,PURPLE)
            result = f"{separate[j]:g}" if side else vec(shared[j])
            label(ax,x,y+(1.35 if side else 1.07),"Output   "+result,13,INK,True)
    return fig


def splitting(data, lab):
    fig, ax = page(2, "Tensor layout", "How Tensor Reshape and Transpose Split Attention Heads",
                   "Zero-based indices   /   Q_packed[0,2,2]   →   Q_reshaped[0,2,1,0]   →   Q_heads[0,1,2,0]   =   "
                   + f"{data['Q'][0,1,2,0]:.1f}")
    stages = [("Packed Query","Q_packed","Batch, Position, Packed feature"),
              ("Reshaped Query","Q_reshaped","Batch, Position, Head, Feature"),
              ("Split Query","Q","Batch, Head, Position, Feature")]
    for x,(name,key,axes) in zip((.56,5.57,10.64),stages):
        label(ax,x,1.88,name,16,BLUE,True)
        label(ax,x,2.32,str(data[key].shape),14,INK,True)
        label(ax,x,2.70,axes,11,SLATE)
    for x, txt in ((3.65,"reshape(B,n,h,d_k)"),(8.65,"transpose(0,2,1,3)")):
        label(ax,x+.55,1.87,txt,10.6,INK,False,"center")
        arrow(ax,x-.14,x+1.22,2.25)
    rule(ax,.55,5.48,15.45)
    for b, y in enumerate((3.61,6.15)):
        tokens = data["tokens"][::1 if not b else -1]
        label(ax,.56,y-.39,f"b = {b}",12,INK,True)
        for j in range(4):
            label(ax,1.44+(j+.5)*.85,y-.39,f"f{j}",11,HEADS[j//2],True,"center")
        matrix(ax,f"pack{b}",data["Q_packed"][b],1.44,y,.85,.51,BLUE,1,split=True,rows=tokens,
               cell=(2,2) if not b else None)
        for r, hue in enumerate(HEADS):
            x = 6.08+r*1.96
            label(ax,x+.85,y-.39,f"Head {r+1}",12,hue,True,"center")
            for i in range(3):
                if not r:
                    label(ax,x-.12,y+(i+.5)*.51,f"i{i}",11,SLATE,False,"right")
                matrix(ax,f"reshape{b}.{i}.{r}",data["Q_reshaped"][b,i,r][None,:],
                       x,y+i*.51,.85,.51,hue,1,cell=(0,0) if (b,i,r)==(0,2,1) else None,
                       separate_rows=True)
            x = 11.52+r*2.12
            label(ax,x+.90,y-.39,f"Head {r+1}",12,hue,True,"center")
            matrix(ax,f"split{b}.{r}",data["Q"][b,r],x,y,.9,.51,hue,1,
                   rows=tokens if not r else None, cell=(2,0) if (b,r)==(0,1) else None)
            ax.add_patch(Rectangle((x,y),1.8,1.53,fc="none",ec=hue,lw=1.5))
    label(ax,8,7.98,"Read the middle stage across each position. In the last stage, read down each head.",
          11.5,SLATE,False,"center")
    return fig


def parallel(data, lab):
    fig, ax = page(3,"Parallel attention","Different Projections Produce Different Attention Patterns",
                   "Synthetic educational projections; not pretrained-model attention measurements.")
    tokens = data["tokens"]
    ax.plot([8,8],[1.75,7.91],color=GRID,lw=1)
    for r, (left, hue) in enumerate(zip((.51,8.27),HEADS)):
        label(ax,left,1.86,f"Head {r+1}",17,hue,True)
        label(ax,left+1.43,1.87,"Same input X    /    Query 2  ·  robot",12,SLATE)
        for j,(role,color) in enumerate(zip(("Query","Key","Value"),(BLUE,GOLD,GREEN))):
            x = left + 1.04 + 2.10*j
            label(ax,x+.92,2.43,role,13,color,True,"center")
            matrix(ax,role[0]+str(r+1),data[role[0]][0,r],x,2.72,.92,.415,color,1,
                   row=1 if j==0 else None,rows=tokens if j==0 else None,size=12)
        label(ax,left+2.93,4.45,"Attention weights",13,PURPLE,True,"center")
        label(ax,left+6.06,4.45,"Head output",13,hue,True,"center")
        # Geometry is shared across both panels. Color uses an absolute scale.
        x,y,w,height = left+1.02,4.83,3.78,2.04
        heat = fig.add_axes([x/16,(9-y-height)/9,w/16,height/9])
        im = heat.imshow(data["A"][0,r],cmap=lab["CMAP"],vmin=0,vmax=1,aspect="auto",
                         interpolation="nearest",origin="upper")
        heat.set_xticks(range(3),tokens)
        heat.set_yticks(range(3),tokens)
        heat.set_ylabel("Query Position",labelpad=2,fontsize=10)
        heat.set_xlabel("Key / Value Source Position",labelpad=5,fontsize=10)
        heat.tick_params(length=0,labelsize=10)
        for i,j in np.ndindex((3,3)):
            label(heat,j,i,f"{data['A'][0,r,i,j]:.6f}",10.5,INK,i==1,"center",gid=f"A{r+1}.{i}.{j}")
        heat.add_patch(Rectangle((-.5,.5),3,1,fill=False,ec=hue,lw=2,clip_on=False))
        matrix(ax,f"Z{r+1}",data["Z_heads"][0,r],left+4.99,y,1.075,.68,hue,5,row=1,size=10.6)
        label(ax,left+6.06,7.28,rf"$Z_{r+1}=A_{r+1}V_{r+1}$",14,INK,False,"center")
    label(ax,5.86,7.89,"Shared scale",10.5,SLATE,True,"right")
    cb = fig.colorbar(im,cax=fig.add_axes([6.25/16,1.04/9,4.00/16,.15/9]),orientation="horizontal")
    cb.set_ticks([0,.25,.5,.75,1])
    cb.ax.tick_params(length=0,labelsize=9,pad=2)
    return fig


def projection(data, lab):
    fig, ax = page(4,"Output projection","Combining Multi-Head Attention Outputs",
                   "Each row keeps its token position. Output projection mixes features within that row.")
    tokens = data["tokens"]
    label(ax,.55,1.90,"01     Concatenate along the feature axis",15,INK,True)
    for r,x in enumerate((1.54,4.81)):
        label(ax,x+1.31,2.51,rf"Head {r+1}   ·   $Z_{r+1}$    (3, 2)",13,HEADS[r],True,"center")
        matrix(ax,f"Z{r+1}",data["Z_heads"][0,r],x,2.87,1.31,.54,HEADS[r],6,
               row=1,rows=tokens if not r else None,size=11.6)
    label(ax,4.49,3.68,"‖",22,SLATE,True,"center")
    arrow(ax,7.65,8.93,3.68,TEAL)
    label(ax,8.28,3.35,"Concat",11,TEAL,True,"center")
    label(ax,12.36,2.51,r"$C$    (3, 4)    ·    Head 1   |   Head 2",13,TEAL,True,"center")
    matrix(ax,"C",data["C"][0],9.28,2.87,1.54,.54,TEAL,6,row=1,split=True,size=12)
    rule(ax,.55,4.87,15.45)
    label(ax,.55,5.28,"02     Project each token",15,INK,True)
    label(ax,5.82,5.28,r"$[a,\,b,\,c,\,d]\quad\longrightarrow\quad[a+c,\ b+d,\ a-c,\ b-d]$",16,INK)
    label(ax,1.36,6.94,r"$C\ \times$",23,TEAL,True,"center")
    label(ax,4.67,5.85,r"Output weights   ·   $W_O$    (4, 4)",12.5,SLATE,True,"center")
    matrix(ax,"W_O",data["W_O"],2.37,6.13,1.15,.445,SLATE,0,size=12.5)
    label(ax,7.43,6.98,"=",23,SLATE,True,"center")
    label(ax,12.36,5.85,r"Projected output   ·   $Y$    (3, 4)",13,GREEN,True,"center")
    matrix(ax,"Y",data["Y"][0],9.28,6.20,1.54,.54,GREEN,6,row=1,rows=tokens,size=12)
    return fig


DRAW = (aggregation, splitting, parallel, projection)


def generate(lab, data, output):
    output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        for name, draw in zip(NAMES, DRAW):
            fig = draw(data, lab)
            try:
                fig.savefig(output/name, format="png", dpi=300, facecolor="white", bbox_inches=None)
            finally:
                plt.close(fig)
            print(name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=FIGURES, help="PNG directory")
    parser.add_argument("--results", type=Path, default=RESULTS, help="Numerical evidence file")
    parser.add_argument("--results-only", action="store_true", help="Skip PNG rendering")
    opts = parser.parse_args()
    lab = load_lab()
    data = measured(lab)
    payload = json.dumps(data, default=as_json, allow_nan=False, ensure_ascii=False, indent=2)
    if not opts.results_only:
        generate(lab, data, opts.output)
    opts.results.parent.mkdir(parents=True, exist_ok=True)
    opts.results.write_text(payload + "\n", encoding="utf-8")
    print(opts.results.name)


if __name__ == "__main__":
    main()
