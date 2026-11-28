"""Paper-specific common fault candidate and full-grid geometry feedback."""
from __future__ import annotations
import numpy as np
import torch
from scipy.optimize import minimize
from geometry import cell_nodes, polygon_penalty, torch_xy_z
from grid_response import HarmonicResponse
torch.set_default_dtype(torch.float64)

def sample_at_z(q, z):
    upper = z > q[1, 2]
    a = torch.where(upper[:, None], q[1], q[0])
    b = torch.where(upper[:, None], q[2], q[1])
    t = (z-a[:, 2])/(b[:, 2]-a[:, 2])
    return a+t[:, None]*(b-a)


class JointFit:
    def __init__(self, before, q0, bounds, rim, topo, raw, contexts, alpha,
                 progress, active, laplacian, *, weight=1e5, witnesses=(), response=None,
                 sequential=False):
        self.sequential = bool(sequential)
        self.defer_response = bool(sequential)
        self.before = torch.tensor(before.copy())
        self.q0 = torch.tensor(q0.copy())
        self.bounds = torch.tensor(bounds)
        self.shape = before.shape
        self.topo, self.raw, self.contexts = topo, raw, contexts
        self.alpha, self.progress, self.weight = float(alpha), float(progress), float(weight)
        self.witnesses = list(witnesses)
        h = np.ptp(bounds, axis=0)[:2]/(np.array(before.shape[:2])-1)
        self.scale = torch.tensor([np.sqrt(np.prod(h)), np.sqrt(np.prod(h)), np.ptp(bounds, axis=0)[2]/2])
        self.area = float(np.prod(h))
        self.nodes = torch.tensor(cell_nodes(before.shape[:2]))
        self.paths = {n:torch.tensor(np.ravel_multi_index(np.array(p).T, before.shape[:2])) for n,p in topo['fault_paths'].items()}
        shared = {tuple(r['node']) for r in topo['memberships']}
        ways = {tuple(e['node']) for entries in topo.get('route_waypoints', {}).values() for e in entries}
        self.fault_pillars = active.copy()
        for node in shared | ways:
            self.fault_pillars[node] = True
        self.known_pillars = self.fault_pillars | rim
        known_mask = np.repeat(self.known_pillars[..., None], 3, axis=2).ravel()
        if response is None or not np.array_equal(response.known, np.flatnonzero(known_mask)):
            response = HarmonicResponse(laplacian, known_mask)
        self.response = response
        self.released_rows = {}
        for name, path in topo['fault_paths'].items():
            rows = np.flatnonzero(~self.known_pillars[tuple(np.asarray(path).T)])
            if rows.size:
                self.released_rows[name] = torch.tensor(rows, dtype=torch.long)
        self.known = torch.tensor(self.response.known)
        self.grid_targets = before.reshape(-1, 3, 3).copy()
        self.normal = []
        self.shared = []
        self.waypoints = []
        self.member_z = {}
        initial, limits = [], []
        ptr = 0
        for n, path in topo['fault_paths'].items():
            c = contexts[n]
            for row, node in enumerate(path):
                node = tuple(node)
                if not active[node] or node in shared or node in ways or rim[node]: continue
                pid = int(np.ravel_multi_index(node, before.shape[:2]))
                candidate = raw[n]['candidate'][row].copy()
                self.grid_targets[pid] = candidate
                normal = np.array(c['normal'])
                v = candidate[:, :2] @ normal
                self.normal.append((pid, ptr, torch.tensor(normal), torch.tensor(v), n, row))
                initial.extend((v/float(self.scale[0])).tolist())
                limits.extend([(c['config'].v_bounds[0]/float(self.scale[0]), c['config'].v_bounds[1]/float(self.scale[0]))]*3)
                ptr += 3
        for relation in topo['memberships']:
            master_name = relation['master_fault']
            master_row = relation['rows'][master_name]
            pid = int(np.ravel_multi_index(relation['node'], before.shape[:2]))
            candidates = [raw[n]['candidate'][row] for n,row in relation['rows'].items()]
            master_target = raw[master_name]['target'][raw[master_name]['target_valid']]
            zlo, zhi = float(master_target[:, 2].min()), float(master_target[:, 2].max())
            low = max(min(float(c[0, 2]) for c in candidates), zlo)
            high = min(max(float(c[2, 2]) for c in candidates), zhi)
            overlap_low = max(float(c[0, 2]) for c in candidates)
            overlap_high = min(float(c[2, 2]) for c in candidates)
            if overlap_high-overlap_low < 1e-6 or high-low < 1e-6:
                raise ValueError('Shared target ranges have no common bend: '+str(relation['node']))
            middle = float(np.clip(np.mean([c[1, 2] for c in candidates]), overlap_low+1e-7, overlap_high-1e-7))
            z = np.array([low, middle, high])
            mats, observations = [], []
            for n,row in relation['rows'].items():
                own = raw[n]['candidate'][row, :, 2].copy()
                if n == master_name:
                    desired = z.copy()
                else:
                    desired = np.array([max(own[0], low), middle, min(own[2], high)])
                if not np.all(np.diff(desired) > 0): raise ValueError('Invalid shared member range')
                self.member_z[n,row] = torch.tensor(desired)
                m = np.zeros((3,3))
                for k,zz in enumerate(desired):
                    s = int(zz>middle); t = (zz-z[s])/(z[s+1]-z[s]); m[k,s:s+2] = [1-t,t]
                mats.append(m); observations.append(raw[n]['candidate'][row, :, :2])
            xy = np.linalg.lstsq(np.concatenate(mats), np.concatenate(observations), rcond=None)[0]
            self.grid_targets[pid] = np.column_stack((xy,z))
            self.shared.append((pid,ptr,relation))
            initial.extend((xy/self.scale[:2].numpy()).ravel().tolist())
            limits.extend([(bounds[0,k]/float(self.scale[k]),bounds[1,k]/float(self.scale[k])) for _ in range(3) for k in range(2)])
            ptr += 6
        for n, entries in topo.get('route_waypoints', {}).items():
            lookup = {tuple(p):i for i,p in enumerate(topo['fault_paths'][n])}
            for e in entries:
                ids = [int(np.ravel_multi_index(e[k],before.shape[:2])) for k in ('node','left','right')]
                flat0 = q0.reshape(-1,3,3)
                offset = flat0[ids[0]]-(1-e['weight'])*flat0[ids[1]]-e['weight']*flat0[ids[2]]
                self.waypoints.append((ids, e['weight'], torch.tensor(offset), n,
                                      [lookup[tuple(e[k])] for k in ('node','left','right')]))
        self.base = torch.tensor(self.grid_targets)
        self.x0 = np.array(initial)
        self.limits = limits
        self.data = {}
        for n,r in raw.items():
            ctx = contexts[n]
            supported = r['supported']
            support = r['raw_support'].sum(1)
            median = float(np.median(support[supported])) if supported.any() else 1.
            confidence = np.zeros(len(support)); confidence[supported] = np.clip(support[supported]/max(median,1e-12),.05,4.)
            points = ctx['points']
            self.data[n] = dict(strike=torch.tensor(ctx['strike']),normal=torch.tensor(ctx['normal']),
                points=torch.tensor(np.column_stack((points[:,:2]@ctx['strike'],points[:,2],points[:,:2]@ctx['normal']))),
                confidence=torch.tensor(confidence),candidate=torch.tensor(r['candidate']),
                supported=torch.tensor(supported),scale=ctx['config'].distance_scale,temperature=ctx['config'].temperature,
                v_bounds=ctx['config'].v_bounds)

    def members_from_grid(self, flat, partial):
        members = {n:flat[path].clone() for n,path in self.paths.items()}
        for _,_,relation in self.shared:
            master = members[relation['master_fault']][relation['rows'][relation['master_fault']]]
            for n,row in relation['rows'].items():
                if n == relation['master_fault']: continue
                z = self.member_z[n,row]
                if partial:
                    old = torch.tensor(self.raw[n]['before'][row,:,2]); z = old+self.alpha*(z-old)
                value = sample_at_z(master,z)
                members[n] = members[n].index_copy(0,torch.tensor([row]),value[None])
        for ids,w,offset,n,rows in self.waypoints:
            value = (1-w)*members[n][rows[1]]+w*members[n][rows[2]]
            if partial: value = value+(1-self.progress)*offset
            flat = flat.index_copy(0,torch.tensor([ids[0]]),value[None])
            for owner,path in self.paths.items():
                at = torch.nonzero(path==ids[0]).flatten()
                if len(at): members[owner] = members[owner].index_copy(0,at,value[None].expand(len(at),-1,-1))
        return flat,members

    def decode(self,x):
        candidate = self.base.clone()
        if self.normal:
            pids = torch.tensor([r[0] for r in self.normal])
            values = []
            for pid,ptr,normal,oldv,_,_ in self.normal:
                xy = self.base[pid,:,:2]+(x[ptr:ptr+3]*self.scale[0]-oldv)[:,None]*normal
                values.append(torch.cat((xy,self.base[pid,:,2:]),-1))
            candidate = candidate.index_copy(0,pids,torch.stack(values))
        for pid,ptr,_ in self.shared:
            val = torch.cat((x[ptr:ptr+6].reshape(3,2)*self.scale[:2],self.base[pid,:,2:]),-1)
            candidate = candidate.index_copy(0,torch.tensor([pid]),val[None])
        candidate,targets = self.members_from_grid(candidate,False)
        old = self.before.reshape(-1,3,3)
        actual = old+self.alpha*(candidate-old)
        actual,members = self.members_from_grid(actual,True)
        # Use total displacement from the fixed regular reference grid.
        known_delta = (actual-self.q0.reshape(-1,3,3)).reshape(-1,3)[self.known]
        # In route A ordinary pillars stay untouched during fault fitting.
        # The same response is evaluated once after the final fault update.
        q = actual.reshape(self.shape) if self.defer_response else self.q0+self.response(known_delta).reshape(self.shape)
        grid = q.reshape(-1,3,3)
        for name, rows in self.released_rows.items():
            members[name] = members[name].index_copy(0, rows, grid[self.paths[name][rows]])
        return q,members,targets

    def geometry(self,q):
        bound=(torch.relu((self.bounds[0]-q)/self.scale).square()+torch.relu((q-self.bounds[1])/self.scale).square()).sum()
        order=torch.relu((1e-7-torch.diff(q[...,2],dim=2))/self.scale[2]).square().sum()
        c=q.reshape(-1,3,3)[self.nodes]
        t=torch.linspace(0,1,9);area=q.new_tensor(0.);crossing=q.new_tensor(0.)
        for s in (0,1):
            xy=c[:,None,:,s,:2]*(1-t[None,:,None,None])+c[:,None,:,s+1,:2]*t[None,:,None,None]
            rev,cr=polygon_penalty(xy,self.area);area+=rev.amax(1).sum();crossing+=cr.amax(1).sum()
        lo,hi=c[:,:,0,2].amax(1),c[:,:,2,2].amin(1)
        knots=torch.sort(c[...,2].reshape(len(c),-1),dim=1).values
        knots=torch.minimum(torch.maximum(knots,lo[:,None]),hi[:,None])
        z=torch.cat((knots,(knots[:,:-1]+knots[:,1:])/2),1)
        rev,cr=polygon_penalty(torch_xy_z(c,z),self.area);eligible=(hi>=lo).to(q.dtype)
        area+=(eligible*rev.amax(1)).sum();crossing+=(eligible*cr.amax(1)).sum()
        for kind in ('parameter','height'):
            rows=[(i,v) for k,i,v in self.witnesses if k==kind]
            if not rows:continue
            ids=torch.tensor([r[0] for r in rows]);v=torch.tensor([r[1] for r in rows]);cc=c[ids]
            if kind=='height':xy=torch_xy_z(cc,v[:,None])
            else:
                seg=(v>=1).to(torch.int64);ar=torch.arange(len(cc))[:,None];br=torch.arange(4)[None,:]
                a,b=cc[ar,br,seg[:,None],:2],cc[ar,br,(seg+1)[:,None],:2]
                xy=(a*(1-(v-seg)[:,None,None])+b*(v-seg)[:,None,None])[:,None]
            rev,cr=polygon_penalty(xy,self.area);area+=rev.sum();crossing+=cr.sum()
        return bound,order,area,crossing

    def objective(self,x):
        q,_,targets=self.decode(x)
        data=q.new_tensor(0.);shape=q.new_tensor(0.);balance=q.new_tensor(0.);vbound=q.new_tensor(0.)
        for n,m in targets.items():
            d=self.data[n];uz=torch.stack((m[:,:,:2]@d['strike'],m[:,:,2]),-1)
            a,b=uz[:,:-1],uz[:,1:];direction=b-a;delta=d['points'][:,None,None,:2]-a[None]
            fraction=torch.clamp((delta*direction[None]).sum(-1)/torch.clamp(direction.square().sum(-1)[None],min=1e-24),0.,1.)
            distance=(delta-fraction[...,None]*direction[None]).square().sum(-1)
            weight=torch.softmax((-distance/d['scale']**2/d['temperature']).flatten(1),dim=1).reshape(distance.shape)
            v=m[:,:,:2]@d['normal'];prediction=(1-fraction)*v[None,:,:-1]+fraction*v[None,:,1:]
            usable=d['supported'][None,:,None]
            data+=.25*(weight*usable*((prediction-d['points'][:,None,None,2])/self.scale[0]).square()).sum()
            target_uz=torch.stack((d['candidate'][:,:,:2]@d['strike'],d['candidate'][:,:,2]),-1)
            shape+=.5*(d['confidence'][:,None,None]*((uz-target_uz)/self.scale[[0,2]]).square()).sum()
            length=torch.sqrt(torch.diff(uz,dim=1).square().sum(-1)+1e-24)
            balance+=(d['confidence']*torch.log(length[:,0]/length[:,1]).square()).sum()
            vbound+=(torch.relu((d['v_bounds'][0]-v)/self.scale[0]).square()+torch.relu((v-d['v_bounds'][1])/self.scale[0]).square()).sum()
        if self.sequential:
            # Basic fault-domain/order requirements remain in both routes.
            # No complete-grid section penalty or ordinary-grid response can
            # influence the sequential fault-fitting objective.
            known_q=q.reshape(-1,3,3)[torch.tensor(np.flatnonzero(self.known_pillars.ravel()))]
            bound=(torch.relu((self.bounds[0]-known_q)/self.scale).square()+torch.relu((known_q-self.bounds[1])/self.scale).square()).sum()
            order=torch.relu((1e-7-torch.diff(known_q[...,2],dim=1))/self.scale[2]).square().sum()
            area=q.new_tensor(0.);crossing=q.new_tensor(0.)
        else:
            bound,order,area,crossing=self.geometry(q)
        total=data+shape+balance+self.weight*(100*(bound+order)+area+10*crossing+vbound)
        return total

    def fun(self,x):
        value=torch.tensor(x,requires_grad=True);loss=self.objective(value);loss.backward()
        return float(loss.detach()),value.grad.detach().numpy().copy()

    def solve(self,initial=None,maxiter=100):
        x=self.x0 if initial is None else np.asarray(initial)
        result=minimize(self.fun,x,jac=True,method='L-BFGS-B',bounds=self.limits,
                        options=dict(maxiter=maxiter,maxls=30,maxcor=15,ftol=1e-12,gtol=1e-7))
        # Re-evaluate at the returned iterate: line-search probes are not results.
        self.fun(result.x)
        with torch.no_grad():q,m,_=self.decode(torch.tensor(result.x))
        return q.numpy(),{n:v.numpy() for n,v in m.items()},result
