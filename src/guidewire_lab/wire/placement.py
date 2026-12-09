"""Natural rod placement, separate from material geometry and solver state."""
import itertools
import numpy as np
from scipy.spatial.transform import Rotation

def rigid_fit(reference,placed):
    a=np.asarray(reference,float);b=np.asarray(placed,float)
    ac=a-a.mean(0);bc=b-b.mean(0);u,s,vt=np.linalg.svd(ac.T@bc);matrix=vt.T@u.T
    if np.linalg.det(matrix)<0:vt[-1]*=-1;matrix=vt.T@u.T
    rotation=Rotation.from_matrix(matrix)
    return rotation,float(np.linalg.norm(rotation.apply(ac)-bc,axis=1).max())

def natural_preinsertion(reference,alignment,anchor,vessel_bounds,clearance_m,grip_at_segment_center=False):
    if not clearance_m>0:raise ValueError('Pre-insertion clearance must be positive')
    ref=np.asarray(reference,float);axis=alignment.apply([1.,0.,0.]);center=.5*(ref[174]+ref[175])
    points=alignment.apply(ref-center)+anchor
    corners=np.array(list(itertools.product(*zip(*np.asarray(vessel_bounds,float)))))
    mouth=float(np.min(corners@axis));shift=mouth-clearance_m-float(np.max(points@axis))
    points+=axis*shift
    marker=int(np.argmin(np.linalg.norm(.5*(points[:-1]+points[1:])-anchor,axis=1)))
    adjustment=0.
    if grip_at_segment_center:
        mids=.5*(points[:-1]+points[1:]);offset=(mids-anchor)@axis
        eligible=np.flatnonzero(offset>=-1e-12)
        marker=int(eligible[np.argmin(np.linalg.norm(mids[eligible]-anchor,axis=1))])
        adjustment=-float(offset[marker]);points+=axis*adjustment
    report=dict(method='natural_shape_coaxial_before_vessel',vessel_entry_axis_m=mouth,
        wire_distal_axis_m=float(np.max(points@axis)),entry_clearance_m=float(mouth-np.max(points@axis)),
        requested_entry_clearance_m=clearance_m,axial_placement_shift_m=shift+adjustment,grip_material_element=marker,
        grip_at_segment_center=grip_at_segment_center,sampling_alignment_shift_m=adjustment,
        stress_free_shape_preserved=True)
    return points,report
