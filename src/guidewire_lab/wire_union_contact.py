"""Reject hidden end-cap contacts inside the union of neighboring rod capsules.

Only tool/rod contacts are considered. Exposed surface contacts, force laws,
rod state and material parameters are unchanged. Newton accepts negative shape
IDs as inactive contact slots in its VBD adjacency and force-collection code.
"""
import warp as wp


@wp.kernel
def remove_hidden_capsule_contacts(count:wp.array(dtype=int),s0:wp.array(dtype=int),s1:wp.array(dtype=int),
    shape_body:wp.array(dtype=int),tool_shapes:wp.array(dtype=int),q:wp.array(dtype=wp.transform),
    point0:wp.array(dtype=wp.vec3),point1:wp.array(dtype=wp.vec3),normal:wp.array(dtype=wp.vec3),
    half_length:wp.array(dtype=float),radius:float,nrod:int,rejected:wp.array(dtype=int)):
    i=wp.tid()
    if i<count[0]:
        a=s0[i];b=s1[i]
        if a>=0 and b>=0:
            ba=shape_body[a];bb=shape_body[b];rod=-1;surface=wp.vec3(0.)
            if ba>=0 and ba<nrod and tool_shapes[b]!=0:
                rod=ba;surface=wp.transform_point(q[ba],point0[i])+normal[i]*radius
            elif bb>=0 and bb<nrod and tool_shapes[a]!=0:
                rod=bb;surface=wp.transform_point(q[bb],point1[i])-normal[i]*radius
            if rod>=0:
                hidden=False
                for side in range(2):
                    other=rod-1+side*2
                    if other>=0 and other<nrod:
                        local=wp.transform_point(wp.transform_inverse(q[other]),surface)
                        z=wp.clamp(local[2],-half_length[other],half_length[other])
                        gap=wp.length(local-wp.vec3(0.,0.,z))
                        # All values are mm. A micrometre-scale tolerance
                        # incorrectly retains shallow, hidden hemispheres;
                        # those still exert axial normal forces at zero mu.
                        if gap<radius-0.00002:hidden=True
                if hidden:
                    s0[i]=-1;s1[i]=-1;wp.atomic_add(rejected,0,1)
