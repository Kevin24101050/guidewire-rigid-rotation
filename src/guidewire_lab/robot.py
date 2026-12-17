"""PhysX articulation setup shared by all scenarios; no USD source writes."""
import numpy as np
import torch
from pxr import Usd,UsdPhysics,PhysxSchema
from isaaclab.sim import SimulationCfg,SimulationContext
from isaaclab_physx.physics.physx_manager_cfg import PhysxCfg
from isaaclab.assets import Articulation,ArticulationCfg
from isaaclab.actuators import ImplicitActuatorCfg

def install_acceleration_compatibility():
    from isaaclab_physx.assets.articulation.articulation_data import ArticulationData
    from isaaclab.utils.warp import ProxyArray
    original=ArticulationData.joint_acc
    def without_fd(self):
        if self._joint_acc_ta is None:self._joint_acc_ta=ProxyArray(self._joint_acc.data)
        return self._joint_acc_ta
    ArticulationData.joint_acc=property(without_fd)
    return lambda:setattr(ArticulationData,'joint_acc',original)

def build_robot(stage,cfg):
    sides=cfg['sides'];root=stage.GetPrimAtPath('/marvin');frozen=[]
    for side in ('L','R'):
        if side not in sides:frozen.append('/marvin/Geometry/base_link/Base_'+side)
    if not cfg['hands']:frozen.extend(['/marvin/wujihand','/marvin/wujihand_left'])
    for path in frozen:
        for prim in Usd.PrimRange(stage.GetPrimAtPath(path),Usd.TraverseInstanceProxies()):
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
    for prim in Usd.PrimRange(root):
        if not prim.IsA(UsdPhysics.Joint):continue
        joint=UsdPhysics.Joint(prim);targets=list(joint.GetBody0Rel().GetTargets())+list(joint.GetBody1Rel().GetTargets())
        if any(any(str(t)==f or str(t).startswith(f+'/') for f in frozen) for t in targets):joint.CreateJointEnabledAttr(False)
    actuators={};initial={};limits={};drives=[]
    for prim in Usd.PrimRange(root):
        if prim.GetTypeName() not in ('PhysicsRevoluteJoint','PhysicsPrismaticJoint'):continue
        if not UsdPhysics.Joint(prim).GetJointEnabledAttr().Get():continue
        name=prim.GetName();angular=prim.IsA(UsdPhysics.RevoluteJoint);kind='angular' if angular else 'linear'
        values={k:prim.GetAttribute(f'drive:{kind}:physics:{k}').Get() for k in ('stiffness','damping','maxForce')}
        if any(v is None for v in values.values()):raise ValueError('Missing authored drive on '+str(prim.GetPath()))
        factor=180/np.pi if angular else 1.
        drives.append(dict(joint=name,usd=values,stiffness_si=values['stiffness']*factor,damping_si=values['damping']*factor))
        lo=float(prim.GetAttribute('physics:lowerLimit').Get());hi=float(prim.GetAttribute('physics:upperLimit').Get())
        if angular:lo,hi=np.deg2rad([lo,hi])
        limits[name]=(lo,hi)
        state=prim.GetAttribute(f'state:{kind}:physics:position');q=state.Get() if state else None
        source=float(np.deg2rad(q)) if angular and q is not None else float(q or 0.)
        margin=min(.01,max(1e-4,(hi-lo)*.01));initial[name]=float(np.clip(source,lo+margin,hi-margin))
    # One implicit group writes the same per-joint parameters in a batch.
    # Separate groups for every joint repeat the command kernels each step.
    actuators={'robot':ImplicitActuatorCfg(
        joint_names_expr=[d['joint'] for d in drives],
        stiffness={d['joint']:d['stiffness_si'] for d in drives},
        damping={d['joint']:d['damping_si'] for d in drives},
        effort_limit_sim={d['joint']:d['usd']['maxForce'] for d in drives})}
    if cfg.get('contact_2b'):
        internal=stage.GetPrimAtPath('/RobotInternalFilter')
        if internal:
            internal.GetRelationship('physics:filteredGroups').SetTargets([])
            internal.GetRelationship('collection:colliders:includes').SetTargets([])
        # Filter only intra-hand/intra-arm URDF knuckle overlap; keep Left <-> Right collision 100% enabled!
        torso = UsdPhysics.CollisionGroup.Define(stage, '/TorsoFilter')
        torso.GetCollidersCollectionAPI().CreateIncludesRel().SetTargets(['/marvin/Geometry/base_link'])
        torso.GetCollidersCollectionAPI().CreateExcludesRel().SetTargets(['/marvin/Geometry/base_link/Base_R', '/marvin/Geometry/base_link/Base_L'])
        torso.CreateFilteredGroupsRel().SetTargets(['/TorsoFilter', '/RightInternalFilter', '/LeftInternalFilter'])
        for grp_path, includes in (
            ('/RightInternalFilter', ['/marvin/Geometry/base_link/Base_R', '/marvin/wujihand']),
            ('/LeftInternalFilter', ['/marvin/Geometry/base_link/Base_L', '/marvin/wujihand_left']),
        ):
            grp = UsdPhysics.CollisionGroup.Define(stage, grp_path)
            grp.GetCollidersCollectionAPI().CreateIncludesRel().SetTargets(includes)
            grp.CreateFilteredGroupsRel().SetTargets([grp_path, '/TorsoFilter'])
    # Legacy option name: this changes the SCENE, including both robot hands.
    physics=PhysxCfg(solver_type=cfg.get('physx_solver_type',1),solve_articulation_contact_last=cfg.get('solve_tool_contacts_last',False),friction_offset_threshold=cfg.get('friction_offset_threshold_m',.04),friction_correlation_distance=cfg.get('friction_correlation_distance_m',.025))
    sim=SimulationContext(SimulationCfg(device='cpu',dt=1/(cfg['exchange_hz']*cfg.get('physx_substeps',1)),gravity=tuple(cfg['gravity']),physics_prim_path='/physicsScene',create_stage_in_memory=False,render_interval=1,use_fabric=cfg.get('use_fabric',False),physics=physics))
    if sim.physics_manager.__name__!='PhysxManager':raise RuntimeError('PhysX backend required')
    fixed=sim.physics_manager.fix_articulation_root(stage.GetPrimAtPath('/marvin/Geometry/base_link'),stage)
    art_api=PhysxSchema.PhysxArticulationAPI.Apply(fixed)
    art_api.CreateEnabledSelfCollisionsAttr(bool(cfg.get('robot_self_collisions',False)))
    if cfg.get('contact_2b'):
        if not art_api.GetEnabledSelfCollisionsAttr().Get() or (internal and internal.GetRelationship('physics:filteredGroups').GetTargets()):
            raise RuntimeError('self collision not enabled')
        print('SELF_COLLISION enabled; robot-wide filter removed',flush=True)
    for kind in ('position','velocity'):
        count=cfg.get(f'robot_{kind}_iterations')
        if count is not None:
            if type(count) is not int or not 1<=count<=255:
                raise ValueError('Robot iterations must be integers in [1, 255]')
            getattr(art_api,f'CreateSolver{kind.title()}IterationCountAttr')(count)
    robot=Articulation(ArticulationCfg(prim_path=str(fixed.GetPath()),spawn=None,init_state=ArticulationCfg.InitialStateCfg(joint_pos=initial),actuators=actuators));sim.reset()
    expected=len(sides)*7+(40 if cfg['hands'] else 0)
    if not robot.is_initialized or len(robot.joint_names)!=expected:raise RuntimeError(f'Expected {expected} DOFs, got {len(robot.joint_names)}')
    by_name={d['joint']:d for d in drives}
    for field,key in [('joint_stiffness','stiffness_si'),('joint_damping','damping_si'),('joint_effort_limits','maxForce')]:
        actual=getattr(robot.data,field).torch[0].cpu().numpy()
        requested=[by_name[n]['usd'][key] if key=='maxForce' else by_name[n][key] for n in robot.joint_names]
        if not np.allclose(actual,requested,rtol=1e-6,atol=1e-7):
            raise RuntimeError(f'Batched robot actuator {field} differs from authored parameters')
    q_init=torch.tensor([[initial[n] for n in robot.joint_names]],dtype=torch.float32)
    return sim,robot,q_init,limits,drives

def reset_pose(sim,robot,q_init,set_target=True):
    robot.write_joint_state_to_sim(q_init,torch.zeros_like(q_init))
    if set_target:robot.set_joint_position_target(q_init)
    robot.write_data_to_sim();sim.step(render=False);robot.update(sim.get_physics_dt())

def step(sim,robot,gravity_compensation=False):
    if gravity_compensation:robot.set_joint_effort_target(robot.data.gravity_compensation_forces.torch[:,robot.num_base_dofs:])
    robot.write_data_to_sim();sim.step(render=False);robot.update(sim.get_physics_dt())
