"""Device-only double-state chain blocks; original material/contact laws live separately."""
import warp as wp

M6 = wp.types.matrix(shape=(6,6),dtype=wp.float64)
V6 = wp.types.vector(length=6,dtype=wp.float64)

@wp.kernel
def cast_float(a:wp.array(dtype=float),b:wp.array(dtype=wp.float64)):
    i=wp.tid();b[i]=wp.float64(a[i])
@wp.kernel
def cast_vec(a:wp.array(dtype=wp.vec3),b:wp.array(dtype=wp.vec3d)):
    i=wp.tid();b[i]=wp.vec3d(a[i])
@wp.kernel
def cast_mat(a:wp.array(dtype=wp.mat33),b:wp.array(dtype=wp.mat33d)):
    i=wp.tid();b[i]=wp.mat33d(a[i])
@wp.kernel
def cast_pose(a:wp.array(dtype=wp.transform),b:wp.array(dtype=wp.transformd)):
    i=wp.tid();p=a[i];b[i]=wp.transformd(wp.vec3d(wp.transform_get_translation(p)),wp.quatd(wp.transform_get_rotation(p)))
@wp.kernel
def cast_quat(a:wp.array(dtype=wp.quat),b:wp.array(dtype=wp.quatd)):
    i=wp.tid();b[i]=wp.quatd(a[i])
@wp.kernel
def lower_vec(a:wp.array(dtype=wp.vec3d),b:wp.array(dtype=wp.vec3)):
    i=wp.tid();b[i]=wp.vec3(a[i])
@wp.kernel
def lower_pose(a:wp.array(dtype=wp.transformd),b:wp.array(dtype=wp.transform)):
    i=wp.tid();b[i]=wp.transform(wp.vec3(wp.transform_get_translation(a[i])),wp.quat(wp.transform_get_rotation(a[i])))

@wp.func
def logq(q0:wp.quatd):
    q=q0
    if q[3]<wp.float64(0.):q=-q
    v=wp.vec3d(q[0],q[1],q[2]);n=wp.length(v)
    result=wp.float64(2.)*v
    if n>wp.float64(1.e-14):result=(wp.float64(2.)*wp.atan2(n,q[3])/n)*v
    return result

@wp.func
def expq(v:wp.vec3d):
    angle=wp.length(v);out=wp.quatd(v[0]*wp.float64(.5),v[1]*wp.float64(.5),v[2]*wp.float64(.5),wp.float64(1.))
    if angle>wp.float64(1.e-14):
        s=wp.sin(wp.float64(.5)*angle)/angle
        out=wp.quatd(v[0]*s,v[1]*s,v[2]*s,wp.cos(wp.float64(.5)*angle))
    return wp.normalize(out)

@wp.kernel
def save_step(q:wp.array(dtype=wp.transformd),prev:wp.array(dtype=wp.transformd),
              v:wp.array(dtype=V6),vprev:wp.array(dtype=V6),q32:wp.array(dtype=wp.transform),inv:wp.array(dtype=float)):
    i=wp.tid();prev[i]=q[i];vprev[i]=v[i]
    if inv[i]==0.:
        q[i]=wp.transformd(wp.vec3d(wp.transform_get_translation(q32[i])),wp.normalize(wp.quatd(wp.transform_get_rotation(q32[i]))))

@wp.kernel
def predict(q:wp.array(dtype=wp.transformd),prev:wp.array(dtype=wp.transformd),target:wp.array(dtype=wp.transformd),
            inv:wp.array(dtype=float),qd:wp.array(dtype=wp.spatial_vector),dt:wp.float64):
    i=wp.tid();pose=q[i]
    if inv[i]>0.:
        old=prev[i];r=wp.transform_get_rotation(old);vel=qd[i]
        p=wp.transform_get_translation(old)+wp.vec3d(wp.spatial_top(vel))*dt
        # Same normalized quaternion Euler prediction used by Newton's integrator.
        omega=wp.vec3d(wp.spatial_bottom(vel));dq=wp.quatd(omega[0],omega[1],omega[2],wp.float64(0.))*r
        r=wp.normalize(r+dq*(dt*wp.float64(.5)))
        pose=wp.transformd(p,r)
    q[i]=pose;target[i]=pose

@wp.kernel
def apply_native_delta(q:wp.array(dtype=wp.transformd),before:wp.array(dtype=wp.transform),after:wp.array(dtype=wp.transform),inv:wp.array(dtype=float)):
    i=wp.tid();a=before[i];b=after[i];old=q[i]
    p=wp.vec3d(wp.transform_get_translation(b));r=wp.quatd(wp.transform_get_rotation(b))
    if inv[i]>0.:
        p=wp.transform_get_translation(old)+wp.vec3d(wp.transform_get_translation(b))-wp.vec3d(wp.transform_get_translation(a))
        dq=wp.quatd(wp.transform_get_rotation(b))*wp.quat_inverse(wp.quatd(wp.transform_get_rotation(a)))
        r=dq*wp.transform_get_rotation(old)
    q[i]=wp.transformd(p,wp.normalize(r))

@wp.kernel
def assemble_system(n:int,dt:wp.float64,q:wp.array(dtype=wp.transformd),target:wp.array(dtype=wp.transformd),
    mass:wp.array(dtype=float),inertia:wp.array(dtype=wp.mat33),inv:wp.array(dtype=float),
    cf:wp.array(dtype=wp.vec3d),ct:wp.array(dtype=wp.vec3d),cl:wp.array(dtype=wp.mat33d),ca:wp.array(dtype=wp.mat33d),cj:wp.array(dtype=wp.mat33d),
    dp:wp.array(dtype=M6),dc:wp.array(dtype=M6),cross:wp.array(dtype=M6),fp:wp.array(dtype=V6),fc:wp.array(dtype=V6),
    force:wp.array(dtype=V6),diag:wp.array(dtype=M6),upper:wp.array(dtype=M6),scales:wp.array(dtype=V6)):
    i=wp.tid();pose=q[i];r=wp.transform_get_rotation(pose);R=wp.quat_to_matrix(r);I=wp.mat33d(inertia[i])
    worldI=R*I*wp.transpose(R);rv=logq(wp.quat_inverse(r)*wp.transform_get_rotation(target[i]))
    f=(wp.transform_get_translation(target[i])-wp.transform_get_translation(pose))*wp.float64(mass[i])/(dt*dt)+cf[i]
    t=R*(I*rv)/(dt*dt)+ct[i];F=V6(f[0],f[1],f[2],t[0],t[1],t[2]);D=M6(wp.float64(0.))
    for a in range(3):
        for b in range(3):
            D[a,b]=cl[i][a,b];D[a+3,b+3]=cj[i][a,b]+worldI[a,b]/(dt*dt)
            D[a+3,b]=ca[i][a,b];D[b,a+3]=ca[i][a,b]
            if a==b:D[a,b]+=wp.float64(mass[i])/(dt*dt)
    if i>0:D+=dc[i-1];F+=fc[i-1]
    if i<n-1:D+=dp[i];F+=fp[i]
    force[i]=F;scale=V6(wp.float64(0.))
    for a in range(6):scale[a]=wp.float64(1.)/wp.sqrt(wp.max(D[a,a],wp.float64(1.e-30)))
    scales[i]=scale;diag[i]=D

@wp.kernel
def scale_system(n:int,diag:wp.array(dtype=M6),cross:wp.array(dtype=M6),scales:wp.array(dtype=V6),
    inv:wp.array(dtype=float),force:wp.array(dtype=V6),B:wp.array(dtype=M6),U:wp.array(dtype=M6),rhs:wp.array(dtype=V6)):
    i=wp.tid();D=diag[i];S=scales[i];f=wp.cw_mul(force[i],S);V=M6(wp.float64(0.))
    for a in range(6):
        for b in range(6):D[a,b]*=S[a]*S[b]
    if inv[i]==0.:D=wp.identity(n=6,dtype=wp.float64);f=V6(wp.float64(0.))
    if i<n-1 and inv[i]>0. and inv[i+1]>0.:
        for a in range(6):
            for b in range(6):V[a,b]=cross[i][a,b]*S[a]*scales[i+1][b]
    B[i]=D;U[i]=V;rhs[i]=f

@wp.func
def chol6(A:M6):
    # Fixed 6x6 scalar expansion avoids dynamically indexed local arrays on CUDA.
    l00 = wp.sqrt(A[0,0])
    l10 = (A[1,0])/l00
    l11 = wp.sqrt(A[1,1]-l10*l10)
    l20 = (A[2,0])/l00
    l21 = (A[2,1]-l20*l10)/l11
    l22 = wp.sqrt(A[2,2]-l20*l20-l21*l21)
    l30 = (A[3,0])/l00
    l31 = (A[3,1]-l30*l10)/l11
    l32 = (A[3,2]-l30*l20-l31*l21)/l22
    l33 = wp.sqrt(A[3,3]-l30*l30-l31*l31-l32*l32)
    l40 = (A[4,0])/l00
    l41 = (A[4,1]-l40*l10)/l11
    l42 = (A[4,2]-l40*l20-l41*l21)/l22
    l43 = (A[4,3]-l40*l30-l41*l31-l42*l32)/l33
    l44 = wp.sqrt(A[4,4]-l40*l40-l41*l41-l42*l42-l43*l43)
    l50 = (A[5,0])/l00
    l51 = (A[5,1]-l50*l10)/l11
    l52 = (A[5,2]-l50*l20-l51*l21)/l22
    l53 = (A[5,3]-l50*l30-l51*l31-l52*l32)/l33
    l54 = (A[5,4]-l50*l40-l51*l41-l52*l42-l53*l43)/l44
    l55 = wp.sqrt(A[5,5]-l50*l50-l51*l51-l52*l52-l53*l53-l54*l54)
    L=M6(wp.float64(0.))
    L[0,0]=l00
    L[1,0]=l10
    L[1,1]=l11
    L[2,0]=l20
    L[2,1]=l21
    L[2,2]=l22
    L[3,0]=l30
    L[3,1]=l31
    L[3,2]=l32
    L[3,3]=l33
    L[4,0]=l40
    L[4,1]=l41
    L[4,2]=l42
    L[4,3]=l43
    L[4,4]=l44
    L[5,0]=l50
    L[5,1]=l51
    L[5,2]=l52
    L[5,3]=l53
    L[5,4]=l54
    L[5,5]=l55
    return L

@wp.func
def solve_chol(L:M6,b:V6):
    y0=(b[0])/L[0,0]
    y1=(b[1]-L[1,0]*y0)/L[1,1]
    y2=(b[2]-L[2,0]*y0-L[2,1]*y1)/L[2,2]
    y3=(b[3]-L[3,0]*y0-L[3,1]*y1-L[3,2]*y2)/L[3,3]
    y4=(b[4]-L[4,0]*y0-L[4,1]*y1-L[4,2]*y2-L[4,3]*y3)/L[4,4]
    y5=(b[5]-L[5,0]*y0-L[5,1]*y1-L[5,2]*y2-L[5,3]*y3-L[5,4]*y4)/L[5,5]
    x5=(y5)/L[5,5]
    x4=(y4-L[5,4]*x5)/L[4,4]
    x3=(y3-L[4,3]*x4-L[5,3]*x5)/L[3,3]
    x2=(y2-L[3,2]*x3-L[4,2]*x4-L[5,2]*x5)/L[2,2]
    x1=(y1-L[2,1]*x2-L[3,1]*x3-L[4,1]*x4-L[5,1]*x5)/L[1,1]
    x0=(y0-L[1,0]*x1-L[2,0]*x2-L[3,0]*x3-L[4,0]*x4-L[5,0]*x5)/L[0,0]
    return V6(x0,x1,x2,x3,x4,x5)

@wp.kernel
def thomas(n:int,B:wp.array(dtype=M6),U:wp.array(dtype=M6),rhs:wp.array(dtype=V6),
           C:wp.array(dtype=M6),y:wp.array(dtype=V6),answer:wp.array(dtype=V6),failure:wp.array(dtype=int)):
    for i in range(n):
        D=B[i];f=rhs[i]
        if i>0:
            lower=wp.transpose(U[i-1]);D-=lower*C[i-1];f-=lower*y[i-1]
        L=chol6(D);G=M6(wp.float64(0.))
        for col in range(6):
            b=V6(wp.float64(0.))
            for row in range(6):b[row]=U[i][row,col]
            x=solve_chol(L,b)
            for row in range(6):G[row,col]=x[row]
        C[i]=G;y[i]=solve_chol(L,f)
        for k in range(6):
            if not wp.isfinite(y[i][k]):failure[0]=1
    for ii in range(n):
        i=n-1-ii;x=y[i]
        if i<n-1:x-=C[i]*answer[i+1]
        answer[i]=x

@wp.kernel
def limit_step(n:int,answer:wp.array(dtype=V6),scales:wp.array(dtype=V6),fraction:wp.array(dtype=wp.float64),max_translation:wp.float64,max_angle:wp.float64):
    i=wp.tid();d=wp.cw_mul(answer[i],scales[i])
    p=wp.length(wp.vec3d(d[0],d[1],d[2]));a=wp.length(wp.vec3d(d[3],d[4],d[5]))
    f=wp.min(wp.float64(1.),wp.min(max_translation/wp.max(p,wp.float64(1.e-30)),max_angle/wp.max(a,wp.float64(1.e-30))))
    wp.atomic_min(fraction,0,f)

@wp.kernel
def update_pose(q:wp.array(dtype=wp.transformd),inv:wp.array(dtype=float),answer:wp.array(dtype=V6),scales:wp.array(dtype=V6),fraction:wp.array(dtype=wp.float64)):
    i=wp.tid()
    if inv[i]>0.:
        d=wp.cw_mul(answer[i],scales[i])*fraction[0];pose=q[i]
        p=wp.transform_get_translation(pose)+wp.vec3d(d[0],d[1],d[2])
        r=expq(wp.vec3d(d[3],d[4],d[5]))*wp.transform_get_rotation(pose)
        q[i]=wp.transformd(p,wp.normalize(r))

@wp.kernel
def finish_velocity(q:wp.array(dtype=wp.transformd),prev:wp.array(dtype=wp.transformd),v:wp.array(dtype=V6),
                    qd:wp.array(dtype=wp.spatial_vector),inv:wp.array(dtype=float),dt:wp.float64):
    i=wp.tid();p=q[i];old=prev[i];vel=qd[i]
    linear=wp.vec3d(wp.spatial_top(vel));omega=wp.vec3d(wp.spatial_bottom(vel))
    if inv[i]>0.:
        linear=(wp.transform_get_translation(p)-wp.transform_get_translation(old))/dt
        omega=logq(wp.transform_get_rotation(p)*wp.quat_inverse(wp.transform_get_rotation(old)))/dt
    v[i]=V6(linear[0],linear[1],linear[2],omega[0],omega[1],omega[2]);qd[i]=wp.spatial_vector(wp.vec3(linear),wp.vec3(omega))

@wp.kernel
def reaction(n:int,anchor:wp.array(dtype=int),q:wp.array(dtype=wp.transformd),prev:wp.array(dtype=wp.transformd),
    vel:wp.array(dtype=V6),vprev:wp.array(dtype=V6),force:wp.array(dtype=V6),mass:wp.array(dtype=float),
    inertia:wp.array(dtype=wp.mat33),body_f:wp.array(dtype=wp.spatial_vector),gravity:wp.array(dtype=wp.vec3),
    dt:wp.float64,wrench_sum:wp.array(dtype=wp.float64),stats:wp.array(dtype=wp.float64),inv:wp.array(dtype=float)):
    i=wp.tid();F=force[i];f=wp.vec3d(F[0],F[1],F[2]);t=wp.vec3d(F[3],F[4],F[5])
    if inv[i]>0.:
        wp.atomic_max(stats,0,wp.length(f));
        for k in range(3):wp.atomic_add(stats,k+1,f[k])
    if i==anchor[0]:
        m=wp.float64(mass[i]);v=vel[i];oldv=vprev[i]
        a=wp.vec3d(v[0]-oldv[0],v[1]-oldv[1],v[2]-oldv[2])/dt
        f+=m*wp.vec3d(gravity[0])+wp.vec3d(wp.spatial_top(body_f[i]))-m*a
        r=wp.quat_to_matrix(wp.transform_get_rotation(q[i]));r0=wp.quat_to_matrix(wp.transform_get_rotation(prev[i]));I=wp.mat33d(inertia[i])
        h=r*I*wp.transpose(r)*wp.vec3d(v[3],v[4],v[5]);h0=r0*I*wp.transpose(r0)*wp.vec3d(oldv[3],oldv[4],oldv[5])
        t+=wp.vec3d(wp.spatial_bottom(body_f[i]))-(h-h0)/dt
        t+=wp.cross(wp.transform_get_translation(q[i]),f)
        for k in range(3):wp.atomic_add(wrench_sum,k,f[k]);wp.atomic_add(wrench_sum,k+3,t[k])


@wp.kernel
def require_iteration(force:wp.array(dtype=V6),inv:wp.array(dtype=float),force_tolerance:wp.float64,torque_tolerance:wp.float64,active:wp.array(dtype=int)):
 i=wp.tid()
 if inv[i]>0.:
  f=force[i]
  if wp.length(wp.vec3d(f[0],f[1],f[2]))>force_tolerance or wp.length(wp.vec3d(f[3],f[4],f[5]))>torque_tolerance:
   wp.atomic_max(active,0,1)
  for j in range(6):
   if not wp.isfinite(f[j]):wp.atomic_max(active,0,1)
