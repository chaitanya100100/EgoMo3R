import numpy as np
import torch
import trimesh


def create_skeleton_mesh(
    skeleton,
    bones,
    joint_radius=0.03,
    bone_radius=0.015,
):
    if isinstance(skeleton, torch.Tensor):
        dtype = skeleton.dtype
        device = skeleton.device
        skeleton = skeleton.detach().cpu().numpy()
        vertices, faces = create_skeleton_mesh(skeleton, bones)
        vertices = torch.from_numpy(vertices).to(dtype).to(device)
        return vertices, faces

    assert len(skeleton.shape) in [2, 3], "Skeleton must be a 2D or 3D array"
    if len(skeleton.shape) == 3:
        vertices_batch = []
        for i in range(skeleton.shape[0]):
            vertices, faces = create_skeleton_mesh(skeleton[i], bones)
            vertices_batch.append(vertices)
        vertices = np.stack(vertices_batch, axis=0)
        return vertices, faces

    N, _ = skeleton.shape

    joint_template = trimesh.creation.icosphere(subdivisions=1, radius=joint_radius)

    meshes = []
    for i in range(N):
        m = joint_template.copy()
        m.apply_translation(skeleton[i])
        meshes.append(m)

    for i, j in bones:
        p1, p2 = skeleton[i], skeleton[j]
        m = trimesh.creation.cylinder(radius=bone_radius, segment=[p1, p2])
        meshes.append(m)

    full_mesh = trimesh.util.concatenate(meshes)
    faces = full_mesh.faces
    vertices = full_mesh.vertices
    return vertices, faces
