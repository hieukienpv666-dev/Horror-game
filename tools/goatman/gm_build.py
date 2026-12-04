import sys, copy, numpy as np
from gm_core import *
import glbio, gm_head
from gm_head import PAL, L2W

OLD = 'old.glb'
import math
HUNCH = dict(spine=math.radians(9), chest=math.radians(12))
THETA = HUNCH['spine'] + HUNCH['chest']
# extra rotation about the parent's x axis for each bone (forward lean of the back; neck/head/shoulders counter it)
DELTA = {'spine': HUNCH['spine'], 'chest': HUNCH['chest'], 'neck': -.5 * THETA, 'head': -.5 * THETA,
         'shoulderL': -.65 * THETA, 'shoulderR': -.65 * THETA}
def qx(a): return np.array([math.sin(a / 2), 0, 0, math.cos(a / 2)])
def qmul(a, b):
    ax, ay, az, aw = a; bx, by, bz, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], -1)

def assemble(parts, outpath, jaw_pivot_world):
    j, b = glbio.load(OLD)
    nodes = copy.deepcopy(j['nodes']); names = [n['name'] for n in nodes]
    ni = {n: i for i, n in enumerate(names)}
    joints = j['skins'][0]['joints']; jnames = [names[k] for k in joints]; jindex = {n: i for i, n in enumerate(jnames)}
    g2 = {'nodes': nodes}
    W, par = glbio.worlds(g2)
    # move the jaw hinge to the back of the skull (animation translation tracks are patched below)
    hid, jid = ni['head'], ni['jaw']
    newt = (np.linalg.inv(W[hid]) @ np.append(jaw_pivot_world, 1))[:3]
    nodes[jid]['translation'] = [float(x) for x in newt]
    W, par = glbio.worlds(g2)
    P = {n: W[ni[n]][:3, 3] for n in names}
    W0 = W
    # hunched bind pose: same bones and translations, only the rotations of the back / neck / head / shoulders change
    nodes_new = copy.deepcopy(nodes)
    for nm, a in DELTA.items():
        nd = nodes_new[ni[nm]]; q0 = np.array(nd.get('rotation', [0, 0, 0, 1]), float)
        nd['rotation'] = [float(v) for v in qmul(qx(a), q0[None])[0]]
    Wn, _ = glbio.worlds({'nodes': nodes_new})
    Mrel = np.stack([Wn[k] @ np.linalg.inv(W0[k]) for k in joints])
    segs = {
        'hips': (P['hips'], P['spine']), 'spine': (P['spine'], P['chest']), 'chest': (P['chest'], P['neck']),
        'neck': (P['neck'], P['head']), 'head': (P['head'], P['head'] + [0, .22, .12]),
        'jaw': (P['jaw'], P['jaw'] + [0, -.04, .26]),
    }
    for s in 'LR':
        x = -1 if s == 'L' else 1
        segs['shoulder' + s] = (P['shoulder' + s], P['forearm' + s]); segs['forearm' + s] = (P['forearm' + s], P['hand' + s])
        segs['hand' + s] = (P['hand' + s], P['hand' + s] + [0, -.34, .04])
        segs['thigh' + s] = (P['thigh' + s], P['shin' + s]); segs['shin' + s] = (P['shin' + s], P['foot' + s])
        segs['foot' + s] = (P['foot' + s], P['foot' + s] + [0, -.34, .08])
    # ---- mesh
    buf = Buf()
    bymat = {}
    for p in parts: bymat.setdefault(p.mat, []).append(p)
    mats = []; prims = []
    for mname, ps in bymat.items():
        V, N, C, J, Wt, F = [], [], [], [], [], []
        off = 0
        for p in ps:
            f = p.f
            ok = np.linalg.norm(np.cross(p.v[f[:, 1]] - p.v[f[:, 0]], p.v[f[:, 2]] - p.v[f[:, 0]]), axis=1) > 1e-12
            f = f[ok]
            jj, ww = weights_for(p, segs, jindex)
            hv = np.append(p.v, np.ones((len(p.v), 1)), 1)
            p.v = np.einsum('nk,nkij,nj->ni', ww, Mrel[jj], hv)[:, :3]
            n = vertex_normals(p.v, f)
            V.append(p.v); N.append(n); C.append(np.clip(p.c, 0, 1)); J.append(jj); Wt.append(ww); F.append(f + off); off += len(p.v)
        V = np.vstack(V).astype(np.float32); N = np.vstack(N).astype(np.float32)
        C = np.hstack([np.vstack(C), np.ones((len(V), 1))]).astype(np.float32)
        J = np.vstack(J).astype(np.uint8); Wt = np.vstack(Wt).astype(np.float32); F = np.vstack(F).astype(np.uint32).reshape(-1)
        a = {'POSITION': buf.add(V, 'VEC3', 5126, 34962, True), 'NORMAL': buf.add(N, 'VEC3', 5126, 34962),
             'COLOR_0': buf.add(C, 'VEC4', 5126, 34962), 'JOINTS_0': buf.add(J, 'VEC4', 5121, 34962), 'WEIGHTS_0': buf.add(Wt, 'VEC4', 5126, 34962)}
        idx = buf.add(F, 'SCALAR', 5125, 34963)
        col = [float(x) for x in glbio_hex(PAL[mname])] + [1.0]
        mats.append({'name': mname, 'pbrMetallicRoughness': {'baseColorFactor': col, 'metallicFactor': 0.0, 'roughnessFactor': 1.0}, 'doubleSided': True})
        prims.append({'attributes': a, 'indices': idx, 'material': len(mats) - 1, 'mode': 4})
    # ---- skin
    ibm = np.stack([np.linalg.inv(Wn[k]).T for k in joints]).astype(np.float32)
    skin = {'joints': joints, 'inverseBindMatrices': buf.add(ibm.reshape(-1, 16), 'MAT4', 5126)}
    if 'skeleton' in j['skins'][0]: skin['skeleton'] = j['skins'][0]['skeleton']
    # ---- animations (copied, jaw translation patched)
    anims = []
    for an in j['animations']:
        samplers = []; chans = []
        for s in an['samplers']:
            i_in = glbio.acc(j, b, s['input']).reshape(-1).astype(np.float32); out = glbio.acc(j, b, s['output'])
            samplers.append({'input': buf.add(i_in, 'SCALAR', 5126, None, True), 'output': None, 'interpolation': s.get('interpolation', 'LINEAR'), '_out': out})
        for c in an['channels']:
            tn = names[c['target']['node']]; path = c['target']['path']
            s = samplers[c['sampler']]
            if path == 'rotation' and tn in DELTA and not s.get('_done'):
                s['_out'] = qmul(qx(DELTA[tn]), np.asarray(s['_out'], float)); s['_done'] = True
            if tn == 'jaw' and path == 'translation': s['_out'] = np.tile(np.array(nodes[jid]['translation']), (len(s['_out']), 1))
            chans.append({'sampler': c['sampler'], 'target': dict(c['target'])})
        for s in samplers:
            s.pop('_done', None); o = s.pop('_out').astype(np.float32); tp = {1: 'SCALAR', 3: 'VEC3', 4: 'VEC4'}[o.shape[1]]
            s['output'] = buf.add(o, tp, 5126)
        anims.append({'name': an['name'], 'samplers': samplers, 'channels': chans})
    nodes = nodes_new
    g = {'asset': {'version': '2.0', 'generator': 'goatman procedural build'}, 'scene': 0, 'scenes': j['scenes'], 'nodes': nodes,
         'meshes': [{'name': 'goat_idle', 'primitives': prims}], 'materials': mats, 'skins': [skin], 'animations': anims}
    write_glb(outpath, g, buf)
    tris = sum(len(p.f) for p in parts) // 1
    return sum(len(p.f) for p in parts)

def glbio_hex(h):
    h = h.lstrip('#'); return [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]

if __name__ == '__main__':
    parts = gm_head.build_head()
    try:
        import gm_body; parts += gm_body.build_body()
    except ImportError: pass
    pivot = L2W([0, -.075, -.045])
    t = assemble(parts, sys.argv[1] if len(sys.argv) > 1 else 'new.glb', pivot)
    print('parts', len(parts), 'tris', t)
