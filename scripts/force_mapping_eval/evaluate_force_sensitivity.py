"""Audit direction-dependent coupling from external point forces to G1 joints."""

import argparse
import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / 'deploy/mujoco_whole_body/g1/g1_29dof_rev_1_0.xml'
FORCE_N = 10.0
AXES = {
    'forward': (1, 0, 0), 'backward': (-1, 0, 0),
    'left': (0, 1, 0), 'right': (0, -1, 0),
    'up': (0, 0, 1), 'down': (0, 0, -1),
}
SURFACE_TARGETS = {
    'torso_back': ('torso_link', 'torso_link', (-0.075, 0.0, 0.24)),
    'torso_chest': ('torso_link', 'torso_link', (0.085, 0.0, 0.24)),
    'torso_left': ('torso_link', 'torso_link', (0.0, 0.12, 0.24)),
    'torso_right': ('torso_link', 'torso_link', (0.0, -0.12, 0.24)),
    **{
        f'torso_{face}_{height}': ('torso_link', 'torso_link', (x, y, z))
        for height, z in [('mid', 0.16), ('low', 0.08)]
        for face, x, y in [
            ('back', -0.09, 0.0), ('chest', 0.09, 0.0),
            ('left', 0.0, 0.12), ('right', 0.0, -0.12),
        ]
    },
    **{
        f'{side}_{region}': (f'{side}_{link}', f'{side}_{link}', (x, sign * y, z))
        for side, sign in [('left', 1), ('right', -1)]
        for region, link, x, y, z in [
            ('upper_arm', 'shoulder_yaw_link', 0.0, 0.045, -0.065),
            ('mid_forearm', 'elbow_link', 0.05, 0.040, 0.0),
            ('distal_forearm', 'elbow_link', 0.085, 0.040, 0.0),
        ]
    },
}


def build_model():
    xml = ET.parse(MODEL)
    xml.find('compiler').set('meshdir', str(MODEL.parent / 'meshes'))
    # The deployment model uses the same fixed offsets for the fused hands.
    for side, sign in [('left', 1), ('right', -1)]:
        wrist = xml.find(f'.//body[@name="{side}_wrist_yaw_link"]')
        ET.SubElement(wrist, 'body', name=f'{side}_hand_mimic',
                      pos=f'0.116 {sign * 0.000016093254} 0.0000046119094')
    return mujoco.MjModel.from_xml_string(ET.tostring(xml.getroot(), encoding='unicode'))


def surface_offset(model, data, body, mesh, target):
    mesh_id = model.mesh(mesh).id
    geom = np.flatnonzero((model.geom_bodyid == body) & (model.geom_dataid == mesh_id)
                          & (model.geom_type == mujoco.mjtGeom.mjGEOM_MESH))[0]
    start = model.mesh_vertadr[mesh_id]
    count = model.mesh_vertnum[mesh_id]
    vertices = model.mesh_vert[start:start + count] @ data.geom_xmat[geom].reshape(3, 3).T
    vertices += data.geom_xpos[geom]
    local = (vertices - data.xpos[body]) @ data.xmat[body].reshape(3, 3)
    return local[np.argmin(np.linalg.norm(local - target, axis=1))]


def sample_poses(standing, rollout, metadata, count):
    time_step = metadata['dt']
    frame = round(6.75 / time_step)
    poses = [('nominal_stand', standing)]
    labels = [{'group': 'nominal_stand', 'trial': None, 'frame': None}]
    joints, valid = rollout['joint_pos'][frame], rollout['valid'][frame]
    for group in ('ee', 'locomotion', 'crouch', 'bend', 'yaw'):
        eligible = [i for i, row in enumerate(metadata['rows'])
                    if row['group'] == group and valid[i] and np.isfinite(joints[i]).all()]
        if not eligible:
            raise ValueError(f'No valid hold frames in {group}')
        selected = np.linspace(0, len(eligible) - 1, min(count, len(eligible)), dtype=int)
        for index in selected:
            trial = eligible[index]
            poses.append((group, dict(zip(metadata['joint_names'], joints[trial]))))
            labels.append({'group': group, 'trial': int(trial), 'frame': frame})
    return poses, labels


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare_layouts(blocks, indices, directions):
    hands = ['original/left_hand_mimic', 'original/right_hand_mimic']
    shoulders = ['original/left_shoulder_roll_link', 'original/right_shoulder_roll_link']
    elbows = ['original/left_elbow_link', 'original/right_elbow_link']
    upper_arms = ['surface/left_upper_arm', 'surface/right_upper_arm']
    mid = ['surface/left_mid_forearm', 'surface/right_mid_forearm']
    distal = ['surface/left_distal_forearm', 'surface/right_distal_forearm']
    layouts = {
        'original': ['original/torso_link', *hands, *shoulders, *elbows],
        'upper_arm_and_mid_forearm': ['surface/torso_back', *hands, *upper_arms, *mid],
        'upper_arm_and_distal_forearm': ['surface/torso_back', *hands, *upper_arms, *distal],
    }
    rows = []
    # Locations with no joint coupling, including pelvis, carry no direction signature.
    # Each layout comparison includes the same seven informative locations.
    for name, layout in layouts.items():
        jac = blocks[:, [indices[point] for point in layout]]
        _, singular, basis = np.linalg.svd(jac, full_matrices=False)
        basis *= (singular > 1e-5)[..., None]
        torque = FORCE_N * np.einsum('da,psaj->psdj', directions, jac)
        magnitude = np.linalg.norm(torque, axis=-1)
        unit = torque / np.maximum(magnitude[..., None], 1e-12)
        projected = np.einsum('psdj,ptkj->pstdk', unit, basis, optimize=True)
        residual = np.sqrt(np.clip(1 - np.square(projected).sum(axis=-1), 0, 1))
        for site in range(len(layout)):
            residual[:, site, site] = np.inf
        best_wrong = np.min(residual, axis=2)[magnitude > 1e-5]
        rows.append({'layout': name, 'n_points_excluding_pelvis': len(layout),
                     'torque_median_Nm': np.median(magnitude),
                     'torque_p10_Nm': np.quantile(magnitude, .1),
                     'wrong_point_residual_median': np.median(best_wrong),
                     'wrong_point_residual_p10': np.quantile(best_wrong, .1)})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--deploy-config', type=Path, required=True)
    parser.add_argument('--force-manifest', type=Path, required=True)
    parser.add_argument('--fixed-anchor-spring-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--poses-per-behavior', type=int, default=20)
    args = parser.parse_args()
    if args.poses_per_behavior < 1:
        parser.error('--poses-per-behavior must be positive')
    args.output.mkdir(parents=True, exist_ok=True)

    deploy = json.loads(args.deploy_config.read_text())
    metadata = json.loads((args.fixed_anchor_spring_dir / 'result.json').read_text())
    standing = dict(zip(deploy['joint_names'], deploy['default_joint_pos']))
    with np.load(args.fixed_anchor_spring_dir / 'traces.npz') as rollout:
        poses, labels = sample_poses(standing, rollout, metadata, args.poses_per_behavior)

    model = build_model()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    hinges = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE)
    joint_names = [model.joint(joint).name for joint in hinges]
    if set(joint_names) != set(standing) or len(joint_names) != 29:
        raise ValueError('The model and deployment configuration must share all 29 G1 joints')
    cols = model.jnt_dofadr[hinges]
    sites = [(f'joint/{name}', model.jnt_bodyid[i], model.jnt_pos[i])
             for i, name in zip(hinges, joint_names)]
    original = json.loads(args.force_manifest.read_text())['points']
    sites.extend((f'original/{point["body"]}', model.body(point['body']).id, point['offset'])
                 for point in original)
    for name, (body, mesh, target) in SURFACE_TARGETS.items():
        body_id = model.body(body).id
        sites.append((f'surface/{name}', body_id, surface_offset(model, data, body_id, mesh, target)))

    blocks = np.empty((len(poses), len(sites), 3, len(joint_names)))
    joint_pos = np.empty((len(poses), len(joint_names)))
    jac = np.zeros((3, model.nv))
    projected = np.zeros(model.nv)
    for p, (_, angles) in enumerate(poses):
        joint_pos[p] = [angles[name] for name in joint_names]
        data.qpos[model.jnt_qposadr[hinges]] = joint_pos[p]
        mujoco.mj_forward(model, data)
        for s, (_, body, offset) in enumerate(sites):
            point = data.xpos[body] + data.xmat[body].reshape(3, 3) @ offset
            mujoco.mj_jac(model, data, jac, None, point, int(body))
            blocks[p, s] = jac[:, cols]
            if p == 0:
                projected.fill(0)
                force = np.array([2.0, -4.0, 1.0])
                mujoco.mj_applyFT(model, data, force, np.zeros(3), point, int(body), projected)
                np.testing.assert_allclose(projected[cols], force @ blocks[p, s], atol=1e-10)

    # Direction coordinates are expressed in the pelvis frame, with x forward and z up.
    # All FK is evaluated with the pelvis rotation set to identity.
    t = np.arange(256) + 0.5
    z = 1 - 2 * t / len(t)
    angle = np.pi * (3 - np.sqrt(5)) * t
    directions = np.column_stack((np.sqrt(1 - z*z) * np.cos(angle),
                                 np.sqrt(1 - z*z) * np.sin(angle), z))
    axis_gain = FORCE_N * np.linalg.norm(blocks, axis=-1)
    svd_u, svd_s, _ = np.linalg.svd(blocks, full_matrices=False)
    gain = FORCE_N * np.linalg.norm(np.einsum('da,psaj->psdj', directions, blocks), axis=-1)

    site_rows, direction_rows, joint_rows = [], [], []
    for s, (name, body, offset) in enumerate(sites):
        # The axis need not have a unique sign. Report the sign pointing downward.
        weak = svd_u[0, s, :, -1].copy()
        if weak[2] > 0:
            weak *= -1
        site_rows.append({
            'point': name, 'body': model.body(body).name,
            'local_x_m': offset[0], 'local_y_m': offset[1], 'local_z_m': offset[2],
            'median_all_Nm': np.median(gain[:, s]), 'p10_all_Nm': np.quantile(gain[:, s], .1),
            'standing_best_Nm': FORCE_N * svd_s[0, s, 0],
            'standing_worst_Nm': FORCE_N * svd_s[0, s, -1],
            'standing_weak_x': weak[0], 'standing_weak_y': weak[1], 'standing_weak_z': weak[2],
        })
        for direction, axis in AXES.items():
            torque = FORCE_N * np.einsum('a,paj->pj', axis, blocks[:, s])
            magnitude = np.linalg.norm(torque, axis=-1)
            median_abs = np.median(np.abs(torque), axis=0)
            top = np.argsort(-median_abs)[:3]
            direction_rows.append({
                'point': name, 'direction': direction,
                'standing_Nm': magnitude[0], 'median_Nm': np.median(magnitude),
                'p10_Nm': np.quantile(magnitude, 0.1),
                'top_joints': ' | '.join(f'{joint_names[j]} {median_abs[j]:.2f}'
                                        for j in top if median_abs[j] >= .01),
            })
            for j, joint in enumerate(joint_names):
                joint_rows.append({
                    'point': name, 'direction': direction, 'joint': joint,
                    'standing_signed_Nm': torque[0, j], 'median_abs_Nm': median_abs[j],
                })

    indices = {name: i for i, (name, _, _) in enumerate(sites)}
    pair_rows = []
    for group, left_name, right_name in [
        ('shoulders', 'original/left_shoulder_roll_link', 'original/right_shoulder_roll_link'),
        ('elbows', 'original/left_elbow_link', 'original/right_elbow_link'),
        ('hands', 'original/left_hand_mimic', 'original/right_hand_mimic'),
        ('upper_arms', 'surface/left_upper_arm', 'surface/right_upper_arm'),
        ('mid_forearms', 'surface/left_mid_forearm', 'surface/right_mid_forearm'),
        ('distal_forearms', 'surface/left_distal_forearm', 'surface/right_distal_forearm'),
    ]:
        left = blocks[:, indices[left_name]]
        right = blocks[:, indices[right_name]]
        for mode, torque in [('both_down', -FORCE_N * (left[:, 2] + right[:, 2])),
                             ('opposed_forward_backward', FORCE_N * (left[:, 0] - right[:, 0]))]:
            magnitude = np.linalg.norm(torque, axis=-1)
            waist_yaw = np.abs(torque[:, joint_names.index('waist_yaw_joint')])
            pair_rows.append({'pair': group, 'mode': mode, 'standing_Nm': magnitude[0],
                              'median_Nm': np.median(magnitude), 'p10_Nm': np.quantile(magnitude, .1),
                              'median_waist_yaw_Nm': np.median(waist_yaw)})

    write_csv(args.output / 'points.csv', site_rows)
    write_csv(args.output / 'directional_summary.csv', direction_rows)
    write_csv(args.output / 'joint_torques.csv', joint_rows)
    write_csv(args.output / 'symmetric_pairs.csv', pair_rows)
    write_csv(args.output / 'layout_comparison.csv', compare_layouts(blocks, indices, directions))
    np.savez_compressed(args.output / 'jacobians.npz', joint_jacobian=blocks, joint_pos=joint_pos,
                        joint_names=joint_names, points=list(indices), sphere_directions=directions,
                        axis_gain_Nm=axis_gain)
    (args.output / 'protocol.json').write_text(json.dumps({
        'force_N': FORCE_N, 'n_directions_on_sphere': len(directions), 'model': str(MODEL),
        'deploy_config': str(args.deploy_config), 'force_manifest': str(args.force_manifest),
        'rollout': str(args.fixed_anchor_spring_dir), 'pose_labels': labels,
    }, indent=2) + '\n')
    print(f'{len(joint_names)} joints, {len(sites)} points, {len(poses)} poses; results in {args.output}')


if __name__ == '__main__':
    main()
