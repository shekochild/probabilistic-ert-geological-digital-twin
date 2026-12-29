"""Preparation of individual-source 2.5D ERT PINN datasets and collocation points."""
from pathlib import Path
import numpy as np

def extract_k_resolved_fields(sub_solutions,k_values,k_weights,n_sources,n_nodes):
    V=np.asarray(sub_solutions)
    k=np.asarray(k_values,float)
    w=np.asarray(k_weights,float)
    expected=(len(k)*n_sources,n_nodes)
    if V.shape!=expected: raise ValueError(f"Expected {expected}, got {V.shape}.")
    if len(w)!=len(k) or not all(np.isfinite(a).all() for a in (V,k,w)): raise ValueError("Invalid fields or integration arrays.")
    if np.any(k<=0): raise ValueError("Wavenumbers must be positive.")
    return {"V_k":V.reshape(len(k),n_sources,n_nodes),"k_values":k,"k_weights":w,
            "n_wavenumbers":len(k),"n_sources":n_sources,"n_nodes":n_nodes}
def reconstruct_integrated_fields(fields):
    return np.sum(fields["k_weights"][:,None,None]*fields["V_k"],axis=0)
def create_dipole_fields(fields,source_a,source_b):
    a,b=np.asarray(source_a,int),np.asarray(source_b,int)
    ns=fields["n_sources"]
    if a.shape!=b.shape or np.any(a<0) or np.any(b<0) or np.any(a>=ns) or np.any(b>=ns): raise ValueError("Invalid source indices.")
    return fields["V_k"][:,a,:]-fields["V_k"][:,b,:]
def create_pinn_training_data(dipole_fields,node_positions,electrode_positions,source_a,source_b,k_values):
    """Legacy five-feature dipole dataset helper; not used by the four-feature PINN."""
    node_positions=np.asarray(node_positions)
    ep=np.asarray(electrode_positions)
    a=np.asarray(source_a,int)
    b=np.asarray(source_b,int)
    ks=np.asarray(k_values,float)
    nk,nm,nn=dipole_fields.shape
    if len(node_positions)!=nn or len(a)!=nm or len(b)!=nm or len(ks)!=nk: raise ValueError("Geometry/data dimensions differ.")
    X=np.empty((nk*nm*nn,5),np.float32)
    Y=np.asarray(dipole_fields,np.float32).reshape(-1,1)
    row=0
    for ik,k in enumerate(ks):
        for m in range(nm):
            end=row+nn
            X[row:end,:2]=node_positions[:,:2]
            X[row:end,2]=ep[a[m],0]
            X[row:end,3]=ep[b[m],0]
            X[row:end,4]=k
            row=end
    return X,Y
def fit_pinn_scalers(X,Y):
    X=np.asarray(X,float)
    Y=np.asarray(Y,float)
    if X.ndim!=2 or X.shape[1]!=5 or np.any(X[:,4]<=0): raise ValueError("Expected legacy five-feature data with positive k.")
    Xt=X.copy()
    Xt[:,4]=np.log10(X[:,4])
    xm=Xt.mean(0)
    xs=Xt.std(0)
    ym=Y.mean(0)
    ys=Y.std(0)
    xs[xs==0]=1.
    ys[ys==0]=1.
    return {"X_mean":xm,"X_std":xs,"Y_mean":ym,"Y_std":ys}
def transform_pinn_data(X,Y,scalers):
    X=np.asarray(X,float).copy()
    X[:,4]=np.log10(X[:,4])
    return (X-scalers["X_mean"])/scalers["X_std"],(np.asarray(Y)-scalers["Y_mean"])/scalers["Y_std"]
def split_pinn_data_by_configuration(X,Y,validation_fraction=.2,random_state=42):
    from sklearn.model_selection import train_test_split
    configs,inv=np.unique(np.asarray(X)[:,2:4],axis=0,return_inverse=True)
    tr,va=train_test_split(np.arange(len(configs)),test_size=validation_fraction,random_state=random_state)
    mt,mv=np.isin(inv,tr),np.isin(inv,va)
    return X[mt],Y[mt],X[mv],Y[mv]
def save_pinn_dataset(path,X,Y):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,X=X,Y=Y)
    return path
def load_pinn_checkpoint(path):
    """Load NumPy .npz physics-data checkpoint (not a torch model checkpoint)."""
    path=Path(path)
    if not path.exists(): raise FileNotFoundError(path)
    with np.load(path) as f: return {k:f[k] for k in f.files}

def create_individual_source_dataset(V_k,node_positions,electrode_positions,k_values):
    V=np.asarray(V_k)
    nodes=np.asarray(node_positions)
    electrodes=np.asarray(electrode_positions)
    ks=np.asarray(k_values,float)
    nk,ns,nn=V.shape
    if len(nodes)!=nn or len(electrodes)!=ns or len(ks)!=nk or np.any(ks<=0) or not np.isfinite(V).all(): raise ValueError("V_k and geometry dimensions are inconsistent.")
    X=np.empty((nk*ns*nn,4),np.float32)
    sid=np.empty(len(X),np.int32)
    nid=np.empty(len(X),np.int32)
    kid=np.empty(len(X),np.int32)
    Y=np.asarray(V,np.float32).reshape(-1,1)
    row=0
    for ik,k in enumerate(ks):
        for isrc in range(ns):
            end=row+nn
            X[row:end,:2]=nodes[:,:2]
            X[row:end,2]=electrodes[isrc,0]
            X[row:end,3]=np.log10(k)
            sid[row:end]=isrc
            nid[row:end]=np.arange(nn)
            kid[row:end]=ik
            row=end
    return X,Y,sid,nid,kid

def prepare_individual_source_data(X_source,Y_source,source_ids,validation_fraction=.2,random_state=42):
    from sklearn.model_selection import train_test_split
    X=np.asarray(X_source)
    Y=np.asarray(Y_source)
    ids=np.asarray(source_ids)
    if X.ndim!=2 or X.shape[1]!=4 or Y.shape!=(len(X),1) or len(ids)!=len(X): raise ValueError("Expected X(n,4), Y(n,1), and source ID per row.")
    tr,va=train_test_split(np.unique(ids),test_size=validation_fraction,random_state=random_state)
    mt,mv=np.isin(ids,tr),np.isin(ids,va)
    Xtr,Xv=X[mt],X[mv]
    Ytr,Yv=Y[mt],Y[mv]
    xm=Xtr.mean(0)
    xs=Xtr.std(0)
    ym=Ytr.mean(0)
    ys=Ytr.std(0)
    xs[xs==0]=1.
    ys[ys==0]=1.
    return {"X_train":((Xtr-xm)/xs).astype(np.float32),"Y_train":((Ytr-ym)/ys).astype(np.float32),
            "X_val":((Xv-xm)/xs).astype(np.float32),"Y_val":((Yv-ym)/ys).astype(np.float32),
            "X_mean":xm,"X_std":xs,"Y_mean":ym,"Y_std":ys,"train_sources":tr,"val_sources":va}

def create_interface_pairs(cell_nodes,node_positions,conductivity,source_positions,k_values,scalers,offset_fraction=.1):
    """Return normalized paired interface features, normals and conductivities."""
    cells=np.asarray(cell_nodes,int)
    xy=np.asarray(node_positions,float)[:,:2]
    sig=np.asarray(conductivity,float).reshape(-1)
    sources=np.asarray(source_positions,float)
    ks=np.asarray(k_values,float)
    if cells.ndim!=2 or cells.shape[1]!=3 or len(cells)!=len(sig): raise ValueError("Expected triangular cells and conductivity per cell.")
    cent=xy[cells].mean(1)
    emap={}
    for ci,t in enumerate(cells):
        for a,b in ((t[0],t[1]),(t[1],t[2]),(t[2],t[0])): emap.setdefault(tuple(sorted((int(a),int(b)))),[]).append(ci)
    rec=[]
    for edge,adj in emap.items():
        if len(adj)!=2: continue
        c1,c2=adj
        if np.isclose(sig[c1],sig[c2]): continue
        p0,p1=xy[list(edge)]
        mid=(p0+p1)/2
        tang=p1-p0
        leng=np.linalg.norm(tang)
        if leng==0: continue
        n=np.array([tang[1],-tang[0]])/leng
        if np.dot(n,cent[c2]-mid)<0: n=-n
        q1=mid-offset_fraction*np.linalg.norm(cent[c1]-mid)*n
        q2=mid+offset_fraction*np.linalg.norm(cent[c2]-mid)*n
        rec.append((q1,q2,n,sig[c1],sig[c2]))
    if not rec: raise ValueError("No conductivity interfaces found.")
    p1=np.array([r[0] for r in rec])
    p2=np.array([r[1] for r in rec])
    normals=np.array([r[2] for r in rec])
    s1=np.array([r[3] for r in rec])
    s2=np.array([r[4] for r in rec])
    f1=[]
    f2=[]
    nn=[]
    a1=[]
    a2=[]
    for xs in sources:
        for k in ks:
            n=len(p1)
            f1.append(np.column_stack((p1,np.full(n,xs),np.full(n,np.log10(k)))))
            f2.append(np.column_stack((p2,np.full(n,xs),np.full(n,np.log10(k)))))
            nn.append(normals)
            a1.append(s1)
            a2.append(s2)
    xm=np.asarray(scalers["X_mean"])
    xstd=np.asarray(scalers["X_std"])
    return {"X_interface_1":((np.concatenate(f1)-xm)/xstd).astype(np.float32),
            "X_interface_2":((np.concatenate(f2)-xm)/xstd).astype(np.float32),
            "normal_vectors":np.concatenate(nn).astype(np.float32),"sigma_1":np.concatenate(a1).astype(np.float32),
            "sigma_2":np.concatenate(a2).astype(np.float32),"n_interfaces":len(p1)}

def extract_boundary_edges(cell_nodes,node_positions,tolerance=None):
    """Extract exterior edges and classify top/bottom/left/right."""
    cells=np.asarray(cell_nodes,int)
    xy=np.asarray(node_positions,float)[:,:2]
    xmin,ymin=xy.min(0)
    xmax,ymax=xy.max(0)
    tol=tolerance if tolerance is not None else 1e-6*max(xmax-xmin,ymax-ymin)
    emap={}
    for ci,t in enumerate(cells):
        for a,b in ((t[0],t[1]),(t[1],t[2]),(t[2],t[0])): emap.setdefault(tuple(sorted((int(a),int(b)))),[]).append(ci)
    edges=[]
    mids=[]
    normals=[]
    lengths=[]
    cids=[]
    labels=[]
    for edge,adj in emap.items():
        if len(adj)!=1: continue
        ci=adj[0]
        p0,p1=xy[list(edge)]
        mid=(p0+p1)/2
        t=p1-p0
        L=np.linalg.norm(t)
        if L==0: continue
        n=np.array([t[1],-t[0]])/L
        if np.dot(n,xy[cells[ci]].mean(0)-mid)>0: n=-n
        x,y=mid
        lab="top" if abs(y-ymax)<=tol else "bottom" if abs(y-ymin)<=tol else "left" if abs(x-xmin)<=tol else "right" if abs(x-xmax)<=tol else "other"
        edges.append(edge)
        mids.append(mid)
        normals.append(n)
        lengths.append(L)
        cids.append(ci)
        labels.append(lab)
    if not mids: raise ValueError("No exterior boundary edges.")
    return {"edges":np.asarray(edges),"midpoints":np.asarray(mids),"normals":np.asarray(normals),
            "lengths":np.asarray(lengths),"adjacent_cells":np.asarray(cids),"cell_ids":np.asarray(cids),
            "labels":np.asarray(labels),"boundary_types":np.asarray(labels)}

def create_boundary_collocation_data(boundary_data,source_positions,k_values,scalers):
    pts=np.asarray(boundary_data["midpoints"],float)
    norms=np.asarray(boundary_data["normals"],float)
    labels=np.asarray(boundary_data.get("labels",boundary_data.get("boundary_types")))
    Xs=[]
    Ns=[]
    Ls=[]
    for xs in np.asarray(source_positions,float):
        for k in np.asarray(k_values,float):
            n=len(pts)
            Xs.append(np.column_stack((pts,np.full(n,xs),np.full(n,np.log10(k)))))
            Ns.append(norms)
            Ls.append(labels)
    X=np.concatenate(Xs)
    X=(X-np.asarray(scalers["X_mean"]))/np.asarray(scalers["X_std"])
    return {"X_boundary":X.astype(np.float32),"normal_vectors":np.concatenate(Ns).astype(np.float32),
            "boundary_types":np.concatenate(Ls),"n_boundary_edges":len(pts)}

def compute_pygimli_mixed_boundary_alpha(boundary_points,boundary_normals,source_x,k_values,sigma_boundary,source_y=0.):
    """pyGIMLi 2.5D Robin coefficient for source and mirror source."""
    from scipy.special import k0,k1
    pts=np.asarray(boundary_points,float)
    normals=np.asarray(boundary_normals,float)
    ks=np.asarray(k_values,float)
    sig=np.asarray(sigma_boundary,float).reshape(-1)
    if pts.shape!=normals.shape or pts.ndim!=2 or pts.shape[1]!=2 or len(sig)!=len(pts): raise ValueError("Boundary array dimensions differ.")
    srcs=(np.array([source_x,source_y]),np.array([source_x,-source_y]))
    out=np.empty((len(ks),len(pts)))
    for ik,k in enumerate(ks):
        den=np.zeros(len(pts))
        num=np.zeros(len(pts))
        for src in srcs:
            rv=pts-src
            r=np.maximum(np.linalg.norm(rv,axis=1),1e-12)
            den+=k0(k*r)
            num+=(np.sum(rv*normals,axis=1)/r)*k1(k*r)
        out[ik]=sig*k*num/np.maximum(den,1e-30)
    return out

def create_mixed_boundary_collocation_data(boundary_data,source_positions,k_values,scalers,conductivity):
    labels=np.asarray(boundary_data.get("labels",boundary_data.get("boundary_types")))
    mask=np.isin(labels,["left","right","bottom"])
    pts=np.asarray(boundary_data["midpoints"],float)[mask]
    normals=np.asarray(boundary_data["normals"],float)[mask]
    cids=np.asarray(boundary_data.get("adjacent_cells",boundary_data.get("cell_ids")),int)[mask]
    sigall=np.asarray(conductivity,float).reshape(-1)
    sig=sigall[cids]
    Xs=[]
    Ns=[]
    Ss=[]
    As=[]
    for xs in np.asarray(source_positions,float):
        for k in np.asarray(k_values,float):
            n=len(pts)
            Xs.append(np.column_stack((pts,np.full(n,xs),np.full(n,np.log10(k)))))
            Ns.append(normals)
            Ss.append(sig)
            As.append(compute_pygimli_mixed_boundary_alpha(pts,normals,xs,[k],sig)[0])
    X=np.concatenate(Xs)
    X=(X-np.asarray(scalers["X_mean"]))/np.asarray(scalers["X_std"])
    return {"X_mixed_boundary":X.astype(np.float32),"mixed_normals":np.concatenate(Ns).astype(np.float32),
            "sigma_boundary":np.concatenate(Ss).astype(np.float32),"alpha_boundary":np.concatenate(As).astype(np.float32),
            "mixed_labels":np.tile(labels[mask],len(Xs))}

def extract_mixed_boundary_data(boundary_geometry,X_boundary_normalized,boundary_labels):
    """Subset prebuilt boundary rows to left/right/bottom edges."""
    labels=np.asarray(boundary_labels)
    mask=np.isin(labels,["left","right","bottom"])
    return {"X_mixed_boundary":np.asarray(X_boundary_normalized)[mask],
            "mixed_normals":np.asarray(boundary_geometry["normals"])[mask],
            "mixed_labels":labels[mask]}


