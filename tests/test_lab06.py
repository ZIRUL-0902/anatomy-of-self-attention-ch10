"""Numerical, layout, interactive and publication-asset checks for Lab 06."""
from pathlib import Path
from unittest import mock
import json
import subprocess
import sys
import tempfile
import unittest

import nbformat
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import generate_ch10_figures as gen

lab = gen.load_lab()
mha = lab["multi_head_self_attention"]
reference = lab["multi_head_attention_reference"]
split, merge = lab["split_heads"], lab["merge_heads"]
softmax, attention = lab["stable_softmax"], lab["scaled_dot_product_attention"]
count, storage = lab["count_mha_parameters"], lab["estimate_attention_storage"]
expected = lab["chapter_references"]()


def close(x, y, atol=1e-12, rtol=0):
    np.testing.assert_equal(np.shape(x), np.shape(y))
    np.testing.assert_allclose(x, y, atol=atol, rtol=rtol, equal_nan=False)


class Canonical(unittest.TestCase):
    def setUp(self):
        self.tokens, self.x, self.blocks, self.wo = lab["canonical_inputs"]()
        self.args = lab["canonical_batch"]()
        self.out = mha(*self.args)

    def test_independent_qkv(self):
        self.assertEqual(self.tokens, ["the","robot","moves"])
        close(self.x, [[.2,.1,-.4,.7],[.3,.8,.1,-.2],[.6,-.1,.5,.4]],0)
        for r in range(2):
            for kind in "QKV":
                w = self.blocks["W_"+kind][r]
                self.assertEqual(w.shape,(4,2))
                projected = self.x @ w
                self.assertEqual(projected.shape,(3,2))
                close(projected,expected[kind+str(r+1)])
                close(self.out[kind][0,r],projected)

    def test_bilinear(self):
        for r in range(2):
            m = self.blocks["W_Q"][r] @ self.blocks["W_K"][r].T
            self.assertLessEqual(np.linalg.matrix_rank(m),2)
            for i,j in np.ndindex(3,3):
                close(self.x[i] @ m @ self.x[j], self.out["S"][0,r,i,j])

    def test_packed_blocks_and_feature_order(self):
        for key,blocks in self.blocks.items():
            w = lab["pack_projection_weights"](blocks)
            close(w,expected[key],0)
            for r,block in enumerate(blocks):
                close(w[:,r*2:r*2+2],block,0)
            projected = np.hstack([self.x @ block for block in blocks])
            close(projected,self.x @ w)
            close(self.out[key[-1]+"_packed"][0], projected)
        close(self.out["Q_packed"][0],expected["Q_packed"])

    def test_fused_qkv_with_unequal_widths(self):
        x,q,k,v,_,_ = lab["unequal_case"]()
        joined = x @ np.hstack((q,k,v))
        parts = np.split(joined,[4,8],axis=-1)
        for part,weight in zip(parts,(q,k,v)):
            close(part,x@weight,rtol=1e-12)

    def test_all_layout_indices(self):
        for packed in [self.out[k+"_packed"] for k in "QKV"]+[np.arange(24).reshape(2,3,4)]:
            heads = split(packed,2)
            self.assertEqual(heads.dtype,packed.dtype)
            self.assertEqual(heads.shape,(2,2,3,2))
            for b,r,i,f in np.ndindex(heads.shape):
                self.assertEqual(heads[b,r,i,f],packed[b,i,2*r+f])
            close(merge(heads),packed,0)
        self.assertEqual(self.out["Q"][0,1,2,0],.6)

    def test_superficially_correct_shape(self):
        t = np.arange(24).reshape(2,3,4)
        good = split(t,2)
        bad = t.reshape(2,2,3,2)
        self.assertEqual(good.shape,bad.shape)
        self.assertEqual(np.count_nonzero(good!=bad),16)
        self.assertEqual((good[0,1,0,0],bad[0,1,0,0]),(2,6))
        wrong_q = self.out["Q_packed"].reshape(good.shape)
        self.assertEqual(wrong_q[0,1,2,0],.6)
        self.assertEqual((self.out["Q"][0,1,0,0],wrong_q[0,1,0,0]),(.2,.3))

    def test_merge_noncontiguous(self):
        t = np.arange(2*4*5*3).reshape(2,4,5,3)[:,::-1,::-1,:]
        close(merge(t),np.concatenate([t[:,r] for r in range(4)],axis=2),0)
        close(split(merge(t),4),t,0)

    def test_all_attention_stages(self):
        for r in range(2):
            for key in ("S","L","A","Z"):
                data = self.out["Z_heads" if key=="Z" else key][0,r]
                close(data,expected[key+str(r+1)],1e-12 if key=="S" else 1e-8)
        close(self.out["L"],self.out["S"]/np.sqrt(2))
        close(self.out["K_T"],self.out["K"].swapaxes(-1,-2),0)

    def test_source_axis(self):
        for inputs in (self.args,lab["unequal_case"]()):
            t = mha(*inputs)
            a = t["A"]
            self.assertTrue((a>=0).all() and (a<=1).all())
            close(a.sum(-1),np.ones(a.shape[:-1]))
            self.assertFalse(np.allclose(a.sum(-2),1))
            for b,r,i in np.ndindex(a.shape[:-1]):
                scores = t["K"][b,r] @ t["Q"][b,r,i] / np.sqrt(t["K"].shape[-1])
                weights = np.exp(scores)  # Moderate test scores only.
                close(a[b,r,i],weights/weights.sum())

    def test_projection_and_feature_concatenation(self):
        z = self.out["Z_heads"]
        c = self.out["C"]
        close(c,np.concatenate((z[:,0],z[:,1]),axis=-1),0)
        close(c[0],expected["C"],1e-8)
        close(self.out["Y"][0],expected["Y"],1e-8)
        a,b,u,v = c.transpose(2,0,1)
        close(self.out["Y"],np.stack([a+u,b+v,a-u,b-v],axis=-1))
        close(self.out["Y"],z[:,0]@self.wo[:2]+z[:,1]@self.wo[2:])

    def test_head_ablation_identity(self):
        z = self.out["Z_heads"]
        saved = z.copy()
        for r in (0,1):
            edited = lab["ablate_head"](z,r)
            close(edited[:,r],np.zeros_like(z[:,r]),0)
            close(edited[:,1-r],saved[:,1-r],0)
            close(merge(edited)@self.wo-self.out["Y"], -z[:,r]@self.wo[2*r:2*r+2])
            close(z,saved,0)

    def test_shape_audit(self):
        audit = lab["shape_audit"](self.args,self.out)
        a,b,c,d,e,f = (2,3,4),(4,4),(2,3,2,2),(2,2,3,2),(2,2,2,3),(2,2,3,3)
        shapes = dict(X=a,W_Q=b,W_K=b,W_V=b,Q_packed=a,K_packed=a,V_packed=a,
                      Q_reshaped=c,Q=d,K=d,V=d,K_T=e,S=f,L=f,A=f,Z_heads=d,Z_transposed=c,C=a,W_O=b,Y=a)
        self.assertEqual(set(audit),set(shapes))
        for name,shape in shapes.items():
            row = audit[name]
            self.assertEqual((row["expected"], row["actual"], row["status"]),(shape,shape,"PASS"))
            self.assertTrue(row["axes"])
        wrong = dict(self.out,Q=self.out["Q_reshaped"])
        self.assertEqual(lab["shape_audit"](self.args,wrong)["Q"]["status"],"FAIL")

    def test_isolated_batch(self):
        x = self.args[0].copy()
        x[1,0] += 1
        changed = mha(x,*self.args[1:])
        for key in self.out:
            close(changed[key][0],self.out[key][0],0)
        self.assertFalse(np.allclose(changed["Y"][1], self.out["Y"][1]))

    def test_one_head_projection_is_retained(self):
        x,q,k,v,wo,_ = self.args
        single = mha(x,q,k,v,wo,1)
        a = softmax((x@q)@(x@k).swapaxes(-1,-2)/2)
        z = a@(x@v)
        close(single["A"][:,0],a)
        close(single["Y"],z@wo)
        self.assertFalse(np.allclose(z,single["Y"]))

    def test_head_reordering(self):
        for args in (self.args,lab["unequal_case"]()):
            base = mha(*args)
            x,q,k,v,wo,h = args
            q,k,v = [np.hstack(np.hsplit(w,2)[::-1]) for w in (q,k,v)]
            wo = np.vstack(np.vsplit(wo,2)[::-1])
            new = mha(x,q,k,v,wo,h)
            close(new["Y"],base["Y"],rtol=1e-12)
            close(new["A"],base["A"][:,::-1])
            close(new["Z_heads"],base["Z_heads"][:,::-1])
            self.assertFalse(np.allclose(new["C"] @ args[4],base["Y"]))
            close(mha(*lab["reorder_heads"](args,[1,0]))["Y"],new["Y"])

    def test_equivariance(self):
        close(self.out["Y"][0,::-1],self.out["Y"][1])
        p = [2,0,1]
        permuted = mha(self.args[0][:,p],*self.args[1:])
        close(permuted["Y"],self.out["Y"][:,p])
        close(permuted["A"],self.out["A"][:,:,p,:][:,:,:,p])

    def test_batch_and_head_loop_independence(self):
        for x in (self.args[0][:1],self.args[0]):
            args = (x,*self.args[1:])
            # The reference must not call the vectorized pipeline, split or merge.
            forbidden = mock.Mock(side_effect=AssertionError("reference shared vector path"))
            keys = ["multi_head_self_attention","scaled_dot_product_attention","split_heads","merge_heads"]
            with mock.patch.dict(lab,dict.fromkeys(keys,forbidden)):
                ref = reference(*args)
            actual = mha(*args)
            self.assertEqual(set(ref),set(actual))
            self.assertEqual(len(ref),15)
            for key in ref:
                close(actual[key],ref[key])
                self.assertEqual(actual[key].dtype,np.float64)

    def test_unequal_axis_sizes(self):
        args = lab["unequal_case"]()
        self.assertEqual([a.shape for a in args[:-1]],[(3,5,6),(6,4),(6,4),(6,6),(6,6)])
        actual, ref = mha(*args), reference(*args)
        for key,shape in dict(Q=(3,2,5,2),K=(3,2,5,2),V=(3,2,5,3),K_T=(3,2,2,5),
                              A=(3,2,5,5),Z_heads=(3,2,5,3),C=(3,5,6),Y=(3,5,6)).items():
            self.assertEqual(actual[key].shape,shape)
        for key in actual:
            close(actual[key],ref[key],rtol=1e-12)

    def test_rectangular_projections_and_single_token(self):
        rng = np.random.default_rng(42)
        for b,n,h,d,k,v in [(2,4,3,7,3,2),(1,1,2,5,1,4),(4,7,1,3,2,1)]:
            args = (*[rng.normal(size=s) for s in [(b,n,d),(d,h*k),(d,h*k),(d,h*v),(h*v,d)]],h)
            actual,ref = mha(*args),reference(*args)
            for key in actual:
                close(actual[key],ref[key],rtol=1e-12)
            if n==1:
                close(actual["Y"],args[0]@args[3]@args[4])


class Boundaries(unittest.TestCase):
    def test_stable_softmax(self):
        x = np.array([[10000.,10001.],[-10001.,-10000.]])
        p = np.array([1.,np.e])/(1+np.e)
        close(softmax(x),np.tile(p,(2,1)))
        close(softmax(x.T,axis=0),softmax(x).T)
        close(softmax([1e308,-1e308]),[1.,0.])
        close(softmax([-1e308,-1e308]),[.5,.5])

    def test_impossible_product(self):
        with self.assertRaises(FloatingPointError):
            attention([[1e308]], [[2.]], [[1.]])

    def test_finite_nonempty_real_input(self):
        for val in ([1+0j],[1+2j],[None],[True],["1"],[np.inf],[np.nan],[],1.):
            with self.subTest(val=val), self.assertRaises(ValueError):
                softmax(val)
        for axis in (2,-3,.1,True):
            with self.assertRaises(ValueError):
                softmax([[1.]],axis)
        batch = lab["canonical_batch"]()
        for i,w in enumerate(batch[:-1]):
            for bad in (w.astype(complex),np.full_like(w,np.nan),w[:0],w[0]):
                with self.assertRaises(ValueError):
                    mha(*batch[:i],bad,*batch[i+1:])

    def test_rank_and_width_errors(self):
        with self.assertRaises(ValueError):
            merge(np.empty((1,1,2)))
        with self.assertRaises(ValueError):
            split(np.ones((2,3)),1)
        for h in (0,False,True,1.0,-2,3,5):
            with self.assertRaises(ValueError):
                split(np.ones((1,2,4)),h)
            with self.assertRaises(ValueError):
                mha(*lab["canonical_batch"]()[:-1],h)
        for blocks in ([],[np.ones((3,2)),np.ones((3,1))],[np.zeros((0,2))]):
            with self.assertRaises(ValueError):
                lab["pack_projection_weights"](blocks)

    def test_incompatible_projection(self):
        batch = lab["canonical_batch"]()
        for i,shape in [(1,(3,4)),(2,(4,2)),(3,(4,5)),(4,(2,4)),(4,(4,3))]:
            for fn in (mha,reference):
                with self.assertRaises(ValueError):
                    fn(*batch[:i],np.ones(shape),*batch[i+1:])

    def test_no_broadcasting_or_bad_kv(self):
        for shapes in [((3,2),(3,3),(3,2)),((2,3),(3,3),(2,2)),((1,3,2),(2,3,2),(2,3,2)),
                       ((2,3,3,2),(2,1,3,2),(2,3,3,2)),((2,),(2,),(2,))]:
            with self.assertRaises(ValueError):
                attention(*(np.ones(s) for s in shapes))

    def test_indices(self):
        for i in (-1,2,1.,True):
            with self.assertRaises(ValueError):
                lab["ablate_head"](np.ones((2,2,3,2)),i)
            with self.assertRaises(ValueError):
                lab["inspect_head"](head_index=i)
        for order in ([0,0],[1],[1,2]):
            with self.assertRaises(ValueError):
                lab["reorder_heads"](lab["canonical_batch"](),order)

    def test_param_counts(self):
        self.assertEqual(count(4,2,2,2),dict(qkv=48,output=16,bias=0,total=64))
        self.assertEqual(count(4,2,2,2,True)["total"],80)
        args = lab["unequal_case"]()
        actual = sum(w.size for w in args[1:5])
        self.assertEqual(count(6,2,2,3)["total"],actual)
        self.assertEqual(count(6,2,2,3,True)["total"],actual+20)
        self.assertEqual(count(768,12,64,64)["total"],2359296)
        self.assertEqual(count(768,12,64,64,True)["total"],2362368)

    def test_fixed_width_vs_fixed_head(self):
        for r in (1,2,4,8,16):
            self.assertEqual(count(512,r,512//r,512//r)["total"],1048576)
            self.assertEqual(count(512,r,64,64)["total"],r*131072)

    def test_bytes_and_mib(self):
        for dtype,scale in [(np.float32,1),("float64",2)]:
            item = storage(2,512,8,dtype)
            self.assertEqual(item["elements"],4194304)
            self.assertEqual(item["bytes"],16777216*scale)
            self.assertEqual(item["MiB"],16*scale)
        for dtype in ("int32", "complex64", "garbage", None):
            with self.assertRaises(ValueError):
                storage(2,512,8,dtype)

    def test_invalid_dimensions(self):
        for d in (0,-2,.5,"8",np.bool_(True)):
            for idx in range(4):
                dims = [4,2,2,2]
                dims[idx]=d
                with self.assertRaises(ValueError):
                    count(*dims)
                if idx<3:
                    with self.assertRaises(ValueError):
                        storage(*dims[:3],"float64")


class Inspector(unittest.TestCase):
    def test_divisors(self):
        for d in lab["MODEL_CHOICES"]:
            valid = lab["valid_heads"](d)
            self.assertEqual(valid,[i for i in range(1,d+1) if d%i==0])
            for h in valid:
                config = lab["architecture"](d,h,2,8,"float32")
                self.assertEqual(config["shapes"]["A"],(2,h,8,8))
                self.assertEqual(config["head_dim"]*h,d)
                self.assertEqual(len(config["shapes"]),20)
        with self.assertRaises(ValueError):
            lab["architecture"](4,3)

    def test_large_case_without_arrays(self):
        fail = mock.Mock(side_effect=AssertionError("unexpected allocation"))
        with mock.patch.multiple(np,zeros=fail,ones=fail,full=fail,empty=fail,array=fail,arange=fail):
            info = lab["architecture"](4096,4096,16,512,"float64")
        self.assertEqual(info["storage"]["MiB"],131072)
        self.assertEqual(info["storage"]["elements"],2**34)

    def test_all_selections(self):
        baseline = mha(*lab["canonical_batch"]())
        for b,r,i in np.ndindex(2,2,3):
            c = lab["inspect_head"](b,r,i)
            for key,field in [("q","Q"),("scores","S"),("logits","L"),("weights","A"),("z","Z_heads")]:
                close(c[key],baseline[field][b,r,i])
            self.assertEqual(c["tokens"][0],("the","moves")[b])
            close(c["Y_new"],baseline["Y"][b,i])
            self.assertEqual(c["l2"],0)

    def test_independent_interventions(self):
        wo = lab["canonical_batch"]()[4]
        for target in (1,0,1,None):
            c = lab["inspect_head"](ablation=target is not None,ablated_head=target or 0)
            start = 2*(target or 0)
            wanted = np.zeros(4) if target is None else -c["C"][start:start+2]@wo[start:start+2]
            close(c["delta"],wanted)
            close(c["l2"],np.linalg.norm(wanted))
            close(c["weights"],expected["A1"][1],1e-8)

    def test_widget_reset_and_menus(self):
        explorer,inspector,s,c = lab["build_widgets"]()
        base_image, base_text = inspector.children[1:]
        snapshot = (bytes(base_image.value),base_text.value)
        s["d_model"].value=4
        self.assertEqual(tuple(s["num_heads"].options),(1,2,4))
        s["num_heads"].value=2
        self.assertIn("No bias 64",explorer.children[-1].value)
        c["batch_index"].value=1
        c["head_index"].value=1
        c["query_index"].value=2
        c["ablation"].value=True
        self.assertFalse(c["ablated_head"].disabled)
        c["ablated_head"].value=1
        self.assertIn("Head 2 zeroed",base_text.value)
        self.assertNotEqual(bytes(base_image.value),snapshot[0])
        c["reset"].click()
        self.assertTrue(c["ablated_head"].disabled)
        self.assertEqual((bytes(base_image.value),base_text.value),snapshot)
        self.assertIn("No bias 64",explorer.children[-1].value)


class Artifacts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = gen.measured(lab)

    def render(self,index):
        with gen.plt.rc_context(gen.STYLE):
            fig = gen.DRAW[index](self.data,lab)
        self.addCleanup(gen.plt.close,fig)
        self.cells = {t.get_gid():t.get_text() for ax in fig.axes for t in ax.texts if t.get_gid()}
        return fig

    def printed(self,name,data,digits):
        for i,j in np.ndindex(data.shape):
            self.assertEqual(self.cells[f"{name}.{i}.{j}"].replace("−","-"),f"{data[i,j]:.{digits}f}")

    def test_notebook(self):
        nb = nbformat.read(gen.NOTEBOOK,4)
        nbformat.validate(nb)
        prose = "\n".join(c.source for c in nb.cells if c.cell_type=="markdown")
        self.assertEqual(prose.count("## Experiment "),8)
        for i in range(1,9):
            self.assertIn(f"## Experiment {i:02d} — ",prose)
        for title in ("Research Discussion","Exercises","Reference Solutions","Lab Summary","References"):
            self.assertIn("## "+title,prose)
        code = "\n".join(c.source for c in nb.cells if c.cell_type=="code")
        for forbidden in ("torch.", "tensorflow", "keras.", "transformers.", "scipy.special", "flash_attn"):
            self.assertNotIn(forbidden,code)

    def test_png_metadata(self):
        self.assertEqual(gen.NAMES,("ch10-01-single-vs-multi-head-aggregation.png",
                                    "ch10-02-head-splitting-tensor-layout.png",
                                    "ch10-03-parallel-head-attention-heatmaps.png",
                                    "ch10-04-head-concatenation-output-projection.png"))
        for filename in gen.NAMES:
            with Image.open(gen.FIGURES/filename) as im:
                self.assertEqual(im.format,"PNG")
                self.assertEqual(im.size,(4800,2700))
                close(im.info["dpi"],[300,300],.01)
                im.verify()

    def test_geometric_comparison(self):
        fig = self.render(0)
        for ax in fig.axes[1:]:
            self.assertEqual(ax.get_aspect(),1.)
            close(ax.lines[0].get_xydata(),[[10,0],[0,10]])
        a,b = fig.axes[1:]
        close(np.vstack([pt.get_offsets() for pt in a.collections]),[[8,2],[2,8]])
        close(b.collections[0].get_offsets(), [[8,8]])
        self.assertGreater(b.collections[0].get_offsets().sum(),10)

    def test_query_layout_printed_values(self):
        self.render(1)
        for b in range(2):
            packed = self.data["X_batch"][b]@np.array(expected["W_Q"])
            self.printed(f"pack{b}",packed,1)
            for r in range(2):
                view = packed[:,2*r:2*r+2]
                self.printed(f"split{b}.{r}",view,1)
                for i in range(3):
                    self.printed(f"reshape{b}.{i}.{r}",view[i:i+1],1)
        self.assertEqual(len(self.cells),72)

    def test_parallel_panels(self):
        fig = self.render(2)
        pictures = [im for ax in fig.axes for im in ax.images]
        self.assertEqual(len(pictures),2)
        for r,im in enumerate(pictures):
            self.assertEqual(im.get_clim(),(0.,1.))
            close(im.get_array(),expected[f"A{r+1}"],1e-8)
            self.assertEqual([t.get_text() for t in im.axes.get_xticklabels()],self.data["tokens"])
            self.assertEqual(im.axes.patches[0].get_y(),.5)
            for key,digits in [("Q",1),("K",1),("V",1),("A",6),("Z_heads",5)]:
                self.printed(key[0]+str(r+1),self.data[key][0,r],digits)

    def test_projection_panels(self):
        self.render(3)
        for r in range(2):
            self.printed(f"Z{r+1}",self.data["Z_heads"][0,r],6)
        self.printed("C",self.data["C"][0],6)
        self.printed("W_O",self.data["W_O"],0)
        self.printed("Y",self.data["Y"][0],6)

    def test_json_evidence(self):
        def reject(value):
            raise ValueError(value)
        saved = json.loads(gen.RESULTS.read_text(encoding="utf-8"),parse_constant=reject)
        for key,current in mha(*lab["canonical_batch"]()).items():
            close(saved[key],current)
        self.assertEqual(len(saved["shape_audit"]),20)
        self.assertEqual(set(saved["validation"]["matrices"]),set(expected))
        for key,record in saved["validation"]["matrices"].items():
            close(record["actual"],expected[key],lab["tolerance"](key))
        self.assertEqual(saved["tokens"],["the","robot","moves"])

    def test_reproducible_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            output, results = path/"figures", path/"evidence.json"
            cmd = [sys.executable,str(Path(gen.__file__).resolve()),"--output",str(output),"--results",str(results)]
            subprocess.run(cmd,cwd=tmp,check=True,stdout=subprocess.PIPE)
            first = {p.name:p.read_bytes() for p in output.glob("*.png")}
            self.assertEqual(set(first),set(gen.NAMES))
            self.assertEqual(json.loads(results.read_bytes()),
                             json.loads(json.dumps(self.data,default=gen.as_json,allow_nan=False)))
            subprocess.run(cmd,cwd=tmp,check=True,stdout=subprocess.PIPE)
            for name in gen.NAMES:
                self.assertTrue(first[name]==(output/name).read_bytes(),name)


if __name__ == "__main__":
    unittest.main()
