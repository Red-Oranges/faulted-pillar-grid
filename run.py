"""Run the sequential/joint pillar-grid experiment with round-specific fault support."""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from inputs import load_inputs, input_hashes, write
from fault_fit import fault_step
from grid_response import pillar_laplacian
from joint_fit import JointFit
from geometry import audit
from evaluate import fault_metrics, classify_grid


def worker_setup():
    global _thread_limit
    _thread_limit=threadpool_limits(limits=1)


def supported_pillars(raw, paths, grid_shape):
    """Shared path nodes inherit support from any of their incident faults."""
    active = np.zeros(grid_shape, dtype=bool)
    for name, path in paths.items():
        supported_nodes = np.asarray(path)[raw[name]['supported']]
        active[tuple(supported_nodes.T)] = True
    return active


def effective_path_rows(path, fault_pillars):
    """Keep the interval between the first and last supported or protected nodes."""
    usable = np.flatnonzero(fault_pillars[tuple(np.asarray(path).T)])
    if len(usable) < 2:
        raise ValueError('A finite fault surface requires at least two supported or protected path nodes')
    return np.arange(usable[0], usable[-1] + 1)


def run(route, output, settings):
    root=Path(__file__).resolve().parent
    output=Path(output).resolve()
    output.mkdir(parents=True,exist_ok=True)
    write(output/'report.json',dict(route=route,status='running'))
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(settings['torch_threads'])
    q0,bounds,rim,topology,contexts,checks=load_inputs(root,settings)
    hashes=input_hashes(root)
    members={n:c['initial'].copy() for n,c in contexts.items()}
    current=q0.copy()
    paths = topology['fault_paths']
    path_nodes = np.zeros(q0.shape[:2], dtype=bool)
    for path in paths.values():
        path_nodes[tuple(np.asarray(path).T)] = True
    lap=pillar_laplacian(q0.shape[:3]);response=None
    sequential=route=='sequential'
    count=settings['outer_rounds']
    log=dict(route=route,status='running',prescribed_candidate_paths=True,roundwise_data_support=True,rounds=[],settings=settings,
             input_sha256=hashes,input_checks=checks)
    write(output/'report.json',log)
    start=perf_counter()
    workers=settings['workers']
    manager=ProcessPoolExecutor(max_workers=workers,initializer=worker_setup) if workers>1 else nullcontext(None)
    with threadpool_limits(limits=1),manager as pool:
        for k in range(1,count+1):
            tick=perf_counter();alpha=1/(count-k+1)
            payload=[(c,members[n]) for n,c in contexts.items()]
            raw=dict(pool.map(fault_step,payload)) if pool else dict(map(fault_step,payload))
            active = supported_pillars(raw, paths, q0.shape[:2])
            if k==1:
                checks['first_fitting_evaluation_matches_original']=all(np.array_equal(raw[n]['before'],c['initial']) for n,c in contexts.items())
                if not checks['first_fitting_evaluation_matches_original']:
                    raise AssertionError('First fitting evaluation changed the supplied initial controls')
            passes=[];witnesses=[];x=None
            attempts=1 if sequential else settings['final_refinement_passes'] if k==count else settings['regular_refinement_passes']
            for refinement in range(attempts):
                weight=settings['geometry_weight']*settings['geometry_weight_multiplier']**refinement
                problem=JointFit(current,q0,bounds,rim,topology,raw,contexts,alpha,k/count,
                                 active,lap,weight=weight,witnesses=witnesses,response=response,sequential=sequential)
                response=problem.response
                limit=settings['inner_max_iterations']*(settings['final_iteration_multiplier'] if k==count else 1)
                trial,new_members,answer=problem.solve(x,maxiter=limit)
                x=answer.x.copy()
                if sequential and k==count:
                    problem.defer_response=False
                    with torch.no_grad():
                        q_t,m_t,_=problem.decode(torch.tensor(x))
                    trial=q_t.numpy();new_members={n:v.numpy() for n,v in m_t.items()}
                    problem.defer_response=True
                geometric=audit(trial,bounds)
                passes.append(dict(weight=weight,iterations=int(answer.nit),
                    solver_success=bool(answer.success),crossing_cells=geometric['crossing_cells'],
                    reversed_cells=geometric['reversed_cells']))
                print(json.dumps(dict(route=route,round=k,refinement=refinement,
                    iterations=int(answer.nit),crossings=geometric['crossing_cells'],reversed=geometric['reversed_cells'])),flush=True)
                if sequential or (geometric['feasible'] and (k<count or answer.success)):break
                witnesses=geometric['witnesses']
            np.testing.assert_array_equal(trial[rim],q0[rim])
            if not np.isfinite(trial).all() or np.diff(trial[...,2],axis=2).min()<=0:
                raise RuntimeError('Non-finite or nonmonotone result; calculation stopped without repair')
            current,members=trial,new_members
            row=dict(round=k,alpha=alpha,passes=passes,seconds=perf_counter()-tick,
                     supported_pillars=int(active.sum()),
                     released_pillars=np.argwhere(path_nodes & ~problem.fault_pillars).tolist())
            log['rounds'].append(row)
            write(output/'report.json',log)
    classes,classification=classify_grid(current)
    values=dict(controls=current,**classes,
        **{n+'_controls':m for n,m in members.items()},
        **{n+'_path':c['path'] for n,c in contexts.items()},
        **{n+'_effective_rows':effective_path_rows(path, problem.fault_pillars) for n,path in paths.items()})
    np.savez_compressed(output/'result.npz',**values)
    unchanged=input_hashes(root)==hashes
    if not unchanged:raise RuntimeError('Input hashes changed during computation')
    final_evaluation=dict(**fault_metrics(contexts,members),skeleton=classification)
    log.update(status='completed',executed_rounds=count,
        final_evaluation=final_evaluation,
        seconds=perf_counter()-start,input_hashes_unchanged=unchanged,
        harmonic_residual=problem.response.residual(current-q0),
        solver_reported_success=bool(answer.success),solver_message=str(answer.message),
        gradient_max=float(np.abs(answer.jac).max()))
    write(output/'report.json',log)
    print(json.dumps(dict(route=route,status=log['status'],evaluation=log['final_evaluation'])),flush=True)
    return log


if __name__=='__main__':
    root=Path(__file__).resolve().parent
    output=root/'results'
    settings=json.loads((root/'config.json').read_text(encoding='utf8'))
    for route in ('sequential','joint'):
        run(route,output/route,settings)
    from evaluate import compare
    compare(output)
    print('Calculation finished. Results saved to '+str(output))
