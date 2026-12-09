"""Bounded Coulomb sticking tangents for compliant jaw normal contacts.

Only selected jaw shapes participate. Multipliers live for one time step;
they are projected onto mu*Fn and cleared on separation or zero friction.
No rod pose, velocity, mass or body flag is prescribed.
"""
import warp as wp


@wp.func
def selected_jaw(shapes:wp.array[int],a:int,b:int):
    selected=False
    if a>=0 and b>=0:selected=shapes[a]!=0 or shapes[b]!=0
    return selected


@wp.func
def project_tangent(trial:wp.vec3d,normal:wp.vec3d,limit:wp.float64):
    tangent=trial-normal*wp.dot(trial,normal)
    result=wp.vec3d(wp.float64(0.))
    if limit>wp.float64(0.):
        length=wp.length(tangent)
        result=tangent
        if length>limit:result=tangent*(limit/length)
    return result


@wp.func
def shared_contact_patch(qa:wp.transformd,qb:wp.transformd,pa:wp.transformd,pb:wp.transformd,
    local_a:wp.vec3d,local_b:wp.vec3d):
    """One spatial contact point, carried back by each body's own motion.

    Using the two penetrated surfaces independently introduces an erroneous
    angular gear ratio and an unbalanced friction couple under soft contact.
    """
    point=(wp.transform_point(qa,local_a)+wp.transform_point(qb,local_b))*wp.float64(.5)
    previous_a=wp.transform_point(pa,wp.transform_point(wp.transform_inverse(qa),point))
    previous_b=wp.transform_point(pb,wp.transform_point(wp.transform_inverse(qb),point))
    return point,previous_a,previous_b


@wp.kernel
def clear_sticking_tangents(count:wp.array[int],shape0:wp.array[int],shape1:wp.array[int],
    selected:wp.array[int],output:wp.array[wp.vec3]):
    """Keep the first primal sweep consistent with the per-step dual history.

    Native contact matching can retain last step's multipliers in reordered
    slots. These jaw multipliers restart at zero, just like their history.
    """
    i=wp.tid()
    if i<count[0] and selected_jaw(selected,shape0[i],shape1[i]):
        output[i]=wp.vec3(0.)


@wp.kernel
def update_sticking_tangents(count:wp.array[int],shape0:wp.array[int],shape1:wp.array[int],
    selected:wp.array[int],shape_body:wp.array[int],q:wp.array[wp.transformd],prev:wp.array[wp.transformd],
    point0:wp.array[wp.vec3],point1:wp.array[wp.vec3],offset0:wp.array[wp.vec3],offset1:wp.array[wp.vec3],
    normals:wp.array[wp.vec3],margin0:wp.array[float],margin1:wp.array[float],
    stiffness:wp.array[float],mu:wp.array[float],history:wp.array[wp.vec3d],output:wp.array[wp.vec3]):
    i=wp.tid()
    if i<count[0]:
        a=shape0[i];b=shape1[i]
        if selected_jaw(selected,a,b):
            ba=shape_body[a];bb=shape_body[b]
            qa=wp.transform_identity(dtype=wp.float64);qb=qa;pa=qa;pb=qa
            if ba>=0:qa=q[ba];pa=prev[ba]
            if bb>=0:qb=q[bb];pb=prev[bb]
            x0=wp.vec3d(point0[i]);x1=wp.vec3d(point1[i]);n=wp.vec3d(normals[i])
            gap=wp.dot(n,wp.transform_point(qb,x1)-wp.transform_point(qa,x0))-wp.float64(margin0[i]+margin1[i])
            fn=wp.max(wp.float64(0.),-wp.float64(stiffness[i])*gap)
            p0=x0+wp.vec3d(offset0[i]);p1=x1+wp.vec3d(offset1[i])
            patch,old_a,old_b=shared_contact_patch(qa,qb,pa,pb,p0,p1)
            du=old_a-old_b
            trial=history[i]-wp.float64(stiffness[i])*(du-n*wp.dot(n,du))
            value=project_tangent(trial,n,wp.float64(mu[i])*fn)
            if gap>=wp.float64(-1e-9):value=wp.vec3d(wp.float64(0.))
            history[i]=value;output[i]=wp.vec3(value)
