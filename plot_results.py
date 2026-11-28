"""Draw results saved by run.py using only PyVista and Matplotlib."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from inputs import load_npz

FAULT_COLORS = ('#0072B2','#D55E00','#009E73','#CC79A7','#E69F00',
                '#56B4E9','#882255','#44AA99','#AA4499','#999933')
CAMERA = ((1.55,-1.0,-0.72),(.5,.31,.05),(0.,0.,-1.))


def polylines(controls):
    import pyvista as pv
    controls=np.asarray(controls).reshape(-1,3,3)
    ids=np.arange(len(controls)*3).reshape(-1,3)
    return pv.PolyData(controls.reshape(-1,3),lines=np.column_stack((np.full(len(ids),3),ids)).ravel())


def fault_surface(controls):
    import pyvista as pv
    faces=[]
    for j in range(len(controls)-1):
        for k in (0,1):
            a,b=3*j+k,3*(j+1)+k
            faces.extend(((3,a,b,b+1),(3,a,b+1,a+1)))
    return pv.PolyData(controls.reshape(-1,3),faces=np.asarray(faces).ravel())


def surface_controls(result, report, name):
    """Select this fault's finite interval; keep all pillars in the grid view."""
    controls = result[name + '_controls']
    rows = result.get(name + '_effective_rows')
    if rows is not None:
        return controls[rows]
    # The supplied arrays predate the effective-row field. Their reports give
    # a half-open row range for any fault whose end was trimmed on export.
    interval = report.get('effective_row_ranges', {}).get(name)
    return controls if interval is None else controls[slice(*interval)]


def setup(plotter):
    plotter.set_background('white')
    plotter.camera_position=CAMERA
    plotter.camera.parallel_projection=False
    plotter.set_scale(zscale=2.)


def plot_comparison(root,folder,output):
    import pyvista as pv
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from PIL import Image
    root,folder,output=Path(root),Path(folder),Path(output)
    routes=('sequential','joint')
    reports = {}
    for route in routes:
        report=folder/route/'report.json'
        if not report.is_file():
            raise FileNotFoundError('Run run.py first to calculate both routes.')
        reports[route] = json.loads(report.read_text(encoding='utf8'))
        if reports[route]['status']!='completed':
            raise RuntimeError('Calculation is incomplete. Run run.py before plotting results.')
    results={r:load_npz(folder/r/'result.npz') for r in routes}
    output.mkdir(parents=True,exist_ok=True)
    captures=[]
    for route in routes:
        result=results[route]
        for mode in ('faults','grid'):
            plotter=pv.Plotter(off_screen=True,window_size=(1600,1250))
            if mode=='grid':
                plotter.add_mesh(polylines(result['controls']),color='#778899',line_width=1.1,opacity=.58,lighting=False)
            for i,name in enumerate(f'F{k:02d}' for k in range(1,11)):
                controls=surface_controls(result, reports[route], name)
                if mode=='faults':
                    points=load_npz(root/'inputs'/(name+'.npz'))['points']
                    plotter.add_mesh(fault_surface(controls),color=FAULT_COLORS[i],opacity=.55,
                                     show_edges=True,edge_color=FAULT_COLORS[i],line_width=.5)
                    plotter.add_points(points,color='#263238',point_size=3,render_points_as_spheres=False)
                plotter.add_mesh(polylines(controls),color=FAULT_COLORS[i],line_width=2.3,lighting=False)
            if mode=='grid':
                bad=np.argwhere(result['cell_class']>=4)
                if len(bad):
                    associated=np.unique((bad[:,None,:]+np.array([[0,0],[1,0],[1,1],[0,1]])).reshape(-1,2),axis=0)
                    plotter.add_mesh(polylines(result['controls'][tuple(associated.T)]),
                                     color='#C51B7D',line_width=3,lighting=False)
            setup(plotter)
            path=output/(route+'_'+mode+'.png')
            plotter.screenshot(str(path));plotter.close()
            captures.append(path)
    # A shared crop removes empty capture margins without changing view or scale.
    boxes=[]
    for path in captures:
        pixels=np.asarray(Image.open(path).convert('RGB'))
        yy,xx=np.nonzero(np.any(pixels<245,axis=2))
        if len(xx):boxes.append((xx.min(),yy.min(),xx.max()+1,yy.max()+1))
    width,height=Image.open(captures[0]).size
    crop=(max(0,min(b[0] for b in boxes)-25),max(0,min(b[1] for b in boxes)-25),
          min(width,max(b[2] for b in boxes)+25),min(height,max(b[3] for b in boxes)+25))
    fig,axes=plt.subplots(2,2,figsize=(8.4,6.2))
    for row,mode in enumerate(('faults','grid')):
        for col,route in enumerate(routes):
            ax=axes[row,col];ax.imshow(Image.open(output/(route+'_'+mode+'.png')).crop(crop));ax.axis('off')
            ax.set_title(('(a)','(b)','(c)','(d)')[row*2+col]+' '+route.capitalize()+' '+('fault fit' if row==0 else 'complete grid'),fontsize=11)
    handles=[Patch(facecolor=c,label=f'F{i+1:02d}') for i,c in enumerate(FAULT_COLORS)]
    handles.extend([Line2D([],[],color='#778899',label='Ordinary pillar'),
                    Line2D([],[],color='#C51B7D',label='Problem-associated pillar')])
    fig.legend(handles=handles,loc='lower center',ncol=6,fontsize=7,frameon=False)
    fig.subplots_adjust(left=.01,right=.99,bottom=.09,top=.96,hspace=.09,wspace=.015)
    fig.savefig(output/'pillar_comparison.png',dpi=450,facecolor='white')
    fig.savefig(output/'pillar_comparison.pdf',facecolor='white');plt.close(fig)

    from matplotlib.colors import ListedColormap,BoundaryNorm
    colors=['#DDE8EF','#AECFB4','#DDD3A2','#D55E9A','#A7195B','#C76D31','#333333']
    fig,axes=plt.subplots(1,2,figsize=(8,4.5))
    for ax,route in zip(axes,routes):
        ax.imshow(results[route]['cell_class'].T,origin='lower',cmap=ListedColormap(colors),
                  norm=BoundaryNorm(np.arange(.5,8),7),interpolation='nearest')
        ax.set(xlabel='I',ylabel='J',title=route.capitalize())
        ax.title.set_fontsize(11)
        ax.tick_params(labelsize=9)
    names=('Convex','Concave','Triangular only','Crossing','Crossing + reversal','Reversal','Collapse')
    fig.legend(handles=[Patch(facecolor=c,label=n) for c,n in zip(colors,names)],
               loc='lower center',ncol=4,fontsize=8,frameon=False)
    fig.subplots_adjust(left=.065,right=.985,bottom=.25,top=.88,wspace=.20)
    fig.savefig(output/'section_classes.png',dpi=450);plt.close(fig)


if __name__=='__main__':
    root=Path(__file__).resolve().parent
    plot_comparison(root,root/'results',root/'plots')
    print('Pillar-grid images saved to '+str(root/'plots'))
