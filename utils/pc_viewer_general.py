import time
import numpy as np
import viser
import viser.transforms as tf
from abc import ABC, abstractmethod
from typing import Dict

from .torch_utils import to_numpy


# ================================================================
# Visualizable base and type-specific implementations
# ================================================================


class Visualizable(ABC):
    """Base class for all viewer elements (point cloud, mesh, trajectory, camera)."""

    def __init__(self, name: str, static: bool):
        self.name = name
        self.static = static
        self.handles = []
        self.frame_nodes = []
        self.gui_visible = None
        self.gui_mode = None

    @staticmethod
    def standardize_input(data, static):
        """Convert data to numpy; return None if data is None. Does not update viewer frame count."""
        if data is None:
            return None
        return to_numpy(data)

    @abstractmethod
    def get_data_length(self):
        """Number of frames (for dynamic) or 1 (for static)."""
        ...

    @abstractmethod
    def render(self, server, node_path, t=None):
        """Create viser handles at node_path for frame t (t=None for static)."""
        ...

    @abstractmethod
    def get_center(self):
        """Points used for scene center/scale computation."""
        ...

    def add_gui_controls(self, server):
        """Add visibility toggle and any type-specific GUI. Called inside the item's folder."""
        cb = server.add_gui_checkbox("show", True)
        self.gui_visible = cb

        @cb.on_update
        def _(e, viz=self):
            if viz.static:
                for h in viz.handles:
                    h.visible = e.target.value

        if not self.static:
            mode = server.add_gui_checkbox("cumulative", False)
            self.gui_mode = mode


class PointCloudVisualizable(Visualizable):
    def __init__(self, viewer, name, points, static=False, *, colors=None, conf=None, point_size=0.005):
        super().__init__(name, static)
        self.points = self.standardize_input(points, static)
        self.colors = self.standardize_input(colors, static)
        self.conf = self.standardize_input(conf, static)
        self.point_size = point_size
        viewer._update_num_frames(self)

    def get_data_length(self):
        if self.static:
            return 1
        return len(self.points)

    def get_center(self):
        pts = [self.points] if self.static else list(self.points)
        return np.stack([x.reshape(-1, 3).mean(0) for x in pts]).mean(0)

    def render(self, server, node_path, t=None):
        points = self.points if t is None else self.points[t]
        points = points.reshape(-1, 3)
        if self.colors is None:
            colors = (0.7, 0.7, 0.7)
        else:
            colors = self.colors if t is None else self.colors[t]
            colors = colors.reshape(-1, 3)
        handle = server.add_point_cloud(node_path, points=points, colors=colors, point_size=self.point_size)
        self.handles.append(handle)

    def filter_points(self, percentage, t=None):
        points = self.points if t is None else self.points[t]
        colors = self.colors if t is None else self.colors[t]
        conf = self.conf if t is None else self.conf[t]
        handle = self.handles[0] if t is None else self.handles[t]
        if conf is None or percentage >= 100:
            handle.points = points
            handle.colors = colors
            return
        threshold = np.percentile(conf, 100 - percentage)
        mask = conf >= threshold
        if isinstance(colors, np.ndarray) and colors.shape == points.shape:
            colors = colors[mask]
        points = points[mask]
        handle.points = points
        handle.colors = colors

    def add_gui_controls(self, server):
        super().add_gui_controls(server)
        sl = server.add_gui_slider("point size", 0.0001, 0.05, 0.0001, self.point_size)
        self.gui_size_slider = sl

        @sl.on_update
        def _(e, viz=self):
            for h in viz.handles:
                h.point_size = e.target.value

        if self.conf is not None:
            sl_conf = server.add_gui_slider("top conf %", 0, 100, 1, 50)

            @sl_conf.on_update
            def _(e, viz=self):
                if viz.static:
                    viz.filter_points(e.target.value, t=None)
                else:
                    for t in range(len(viz.points)):
                        viz.filter_points(e.target.value, t=t)


class MeshVisualizable(Visualizable):
    def __init__(
        self, viewer, name, vertices, faces, static=False, *, color=(0.7, 0.8, 1.0), opacity=None, wireframe=False
    ):
        super().__init__(name, static)
        self.vertices = self.standardize_input(vertices, static)
        self.faces = self.standardize_input(faces, True)
        self.color = color
        self.opacity = opacity
        self.wireframe = wireframe
        viewer._update_num_frames(self)

    def get_data_length(self):
        if self.static:
            return 1
        return len(self.vertices)

    def get_center(self):
        verts = [self.vertices] if self.static else list(self.vertices)
        return np.stack([x.reshape(-1, 3).mean(0) for x in verts]).mean(0)

    def render(self, server, node_path, t=None):
        vertices = self.vertices if t is None else self.vertices[t]
        handle = server.add_mesh_simple(
            node_path,
            vertices=vertices,
            faces=self.faces,
            color=self.color,
            opacity=self.opacity,
            wireframe=self.wireframe,
        )
        self.handles.append(handle)


class TrajectoryVisualizable(Visualizable):
    def __init__(self, viewer, name, poses, static=False, *, axes_length=0.15, color=(236, 0, 236)):
        super().__init__(name, static)
        self.poses = self.standardize_input(poses, static=False)
        self.axes_length = axes_length
        self.origin_color = color
        viewer._update_num_frames(self)

    def get_data_length(self):
        return len(self.poses)

    def get_center(self):
        return np.stack([p[:3, 3] for p in self.poses]).mean(0)

    def render(self, server, node_path, t=None):
        assert t is not None, "Trajectories are always dynamic and require t"
        pose = self.poses[t]
        R, p = pose[:3, :3], pose[:3, 3]
        handle = server.add_frame(
            node_path,
            wxyz=tf.SO3.from_matrix(R).wxyz,
            position=p,
            axes_length=self.axes_length,
            axes_radius=0.01,
            origin_color=self.origin_color,
        )
        self.handles.append(handle)


class CameraVisualizable(Visualizable):
    def __init__(
        self,
        viewer,
        name,
        extrinsics,
        static=False,
        *,
        intrinsics=None,
        images=None,
        scale=0.1,
        color=(50, 205, 50),
        line_width=3.0,
    ):
        super().__init__(name, static)
        extrinsics = self.standardize_input(extrinsics, static)
        intrinsics = self.standardize_input(intrinsics, static)
        images = self.standardize_input(images, static)
        if static and extrinsics is not None and extrinsics.ndim == 2:
            extrinsics = extrinsics[None, ...]
            intrinsics = intrinsics[None, ...] if intrinsics is not None else None
            images = images[None, ...] if images is not None else None
        self.extrinsics = extrinsics
        self.intrinsics = intrinsics
        self.images = images
        self.scale = scale
        self.color = color
        self.line_width = line_width
        viewer._update_num_frames(self)

    def get_data_length(self):
        if self.static:
            return 1
        return len(self.extrinsics)

    def get_center(self):
        return np.stack([x[:3, 3] for x in self.extrinsics]).mean(0)

    @staticmethod
    def _get_fov_aspect(K):
        if K is None:
            K = np.array([[150.0 / 512, 0.0, 255.5 / 512], [0.0, 150.0 / 512, 255.5 / 512], [0.0, 0.0, 1.0]])
        focal = (K[0, 0] + K[1, 1]) / 2
        fov = 2 * np.arctan(K[0, 2] / focal)
        aspect = K[0, 2] / K[1, 2]
        return fov, aspect

    def render(self, server, node_path, t=None):
        idxs = list(range(len(self.extrinsics))) if self.static else [t]
        for idx in idxs:
            pose = self.extrinsics[idx]
            intrinsics = self.intrinsics[idx] if self.intrinsics is not None else None
            image = self.images[idx] if self.images is not None else None
            fov, aspect = self._get_fov_aspect(intrinsics)
            R, p = pose[:3, :3], pose[:3, 3]
            handle = server.add_camera_frustum(
                node_path,
                fov=fov,
                aspect=aspect,
                scale=self.scale,
                wxyz=tf.SO3.from_matrix(R).wxyz,
                position=p,
                color=self.color,
                image=image,
                line_width=self.line_width,
            )
            self.handles.append(handle)


def setup_scene_lighting(server, add_manual=False):
    """
    Standalone lighting controller for a viser server using three point lights.
    """
    gui_default_lights = server.gui.add_checkbox("Default lights", initial_value=False)
    gui_default_shadows = server.gui.add_checkbox("Default shadows", initial_value=False)

    gui_default_lights.on_update(
        lambda _: server.scene.configure_default_lights(gui_default_lights.value, gui_default_shadows.value)
    )
    gui_default_shadows.on_update(
        lambda _: server.scene.configure_default_lights(gui_default_lights.value, gui_default_shadows.value)
    )

    if not add_manual:
        return

    light_configs = [
        {"pos": (8.0, 8.0, 16.0), "name": "Point Light A", "color": (255, 255, 255)},
        {"pos": (-8.0, 8.0, 16.0), "name": "Point Light B", "color": (255, 255, 255)},
        {"pos": (-8.0, -8.0, 16.0), "name": "Point Light C", "color": (255, 255, 255)},
        {"pos": (8.0, -8.0, 16.0), "name": "Point Light D", "color": (255, 255, 255)},
    ]

    lights = []
    for i, config in enumerate(light_configs):
        control_path = f"/lights/point_{i}"
        # Add transform controls so you can move the light in the 3D view
        server.scene.add_transform_controls(control_path, position=config["pos"], scale=1.0)
        server.scene.add_label(f"{control_path}/label", config["name"])

        light = server.scene.add_light_point(
            name=f"{control_path}/light",
            color=config["color"],
            intensity=50.0,
            cast_shadow=(i == 0),
        )
        lights.append(light)

    with server.gui.add_folder("Lights"):
        gui_color = server.gui.add_rgb("Color", initial_value=config["color"])
        gui_intensity = server.gui.add_slider("Intensity", min=0.0, max=100.0, step=0.5, initial_value=30.0)
        gui_shadows = server.gui.add_checkbox("Shadows", True)

        @gui_color.on_update
        def _(_, gc=gui_color):
            for l in lights:
                l.color = gc.value

        @gui_intensity.on_update
        def _(_, gi=gui_intensity):
            for l in lights:
                l.intensity = gi.value

        @gui_shadows.on_update
        def _(_, gs=gui_shadows):
            for l in lights[:1]:
                l.cast_shadow = gs.value


class PointCloudViewer:
    # ================================================================
    # PointCloudViewer
    # ================================================================
    """
    Generalized viewer for static and dynamic 3D data.
    """

    def __init__(self, port: int = 8080):
        # --- Server Setup ---
        self.server = viser.ViserServer(port=port)
        self.server.set_up_direction("-y")

        # --- Data Storage ---
        self._visualizables: Dict[str, Visualizable] = {}
        self.num_frames = 0

        # --- GUI State ---
        self._setup_viewport_gui()

    # ================================================================
    # Public API for Adding Data
    # ================================================================

    def add_point_cloud(self, name, *args, **kwargs):
        self._visualizables[name] = PointCloudVisualizable(self, name, *args, **kwargs)

    def add_mesh(self, name, *args, **kwargs):
        self._visualizables[name] = MeshVisualizable(self, name, *args, **kwargs)

    def add_trajectory(self, name, *args, **kwargs):
        self._visualizables[name] = TrajectoryVisualizable(self, name, *args, **kwargs)

    def add_camera(self, name, *args, **kwargs):
        self._visualizables[name] = CameraVisualizable(self, name, *args, **kwargs)

    # ================================================================
    # Internal Data Handling
    # ================================================================

    def _update_num_frames(self, viz: Visualizable) -> None:
        """Update global num_frames when a non-static visualizable is added."""
        if not viz.static:
            self.num_frames = max(self.num_frames, viz.get_data_length())

    # ================================================================
    # Rendering & GUI
    # ================================================================

    def setup_viewport_control_gui(self):
        with self.server.add_gui_folder("Viewport Controls (Adv)"):
            self.gui_cam_config = self.server.add_gui_text(
                "Config String", initial_value="[wxyz], [pos]", hint="Paste camera config here"
            )
            self.gui_get_cam = self.server.add_gui_button("Get Current Config")
            self.gui_set_cam = self.server.add_gui_button("Apply Config to View")

        @self.gui_get_cam.on_click
        def _(event):
            client = event.client
            if client:
                wxyz = client.camera.wxyz
                pos = client.camera.position
                look_at = client.camera.look_at
                conf_str = f"{np.array2string(wxyz, separator=',')}, {np.array2string(pos, separator=',')}, {np.array2string(look_at, separator=',')}"
                # Clean up brackets and spaces for a cleaner string
                conf_str = conf_str.replace("[", "").replace("]", "").replace(" ", "")
                self.gui_cam_config.value = conf_str

        @self.gui_set_cam.on_click
        def _(event):
            client = event.client
            if client:
                try:
                    # Parse the comma-separated string back into floats
                    vals = [float(x) for x in self.gui_cam_config.value.split(",")]
                    if len(vals) == 10:
                        with client.atomic():
                            client.camera.look_at = np.array(vals[7:10])
                            client.camera.wxyz = np.array(vals[:4])
                            client.camera.position = np.array(vals[4:7])
                except ValueError:
                    print("Invalid camera configuration format. Expected 10 comma-separated numbers.")

    def _setup_viewport_gui(self):
        """Viewport controls separate from specific objects."""
        with self.server.add_gui_folder("Viewport Controls"):
            self.gui_reset_up = self.server.add_gui_button("Reset Up Direction")
            self.gui_reset_up_z = self.server.add_gui_button("Reset Up Direction to Z")
            self.gui_center_view = self.server.add_gui_button("Center Camera View")
            self.gui_near = self.server.add_gui_slider("Near", min=0.01, max=10.0, step=0.01, initial_value=0.01)
            self.gui_far = self.server.add_gui_slider("Far", min=1.0, max=1000.0, step=1.0, initial_value=1000.0)
            self.gui_fov = self.server.add_gui_slider("FoV", min=10.0, max=120.0, step=1.0, initial_value=75.0)

        @self.gui_reset_up.on_click
        def _(event):
            client = event.client
            if client:
                client.camera.up_direction = tf.SO3(client.camera.wxyz) @ np.array([0.0, -1.0, 0.0])

        @self.gui_reset_up_z.on_click
        def _(event):
            client = event.client
            if client:
                client.camera.up_direction = np.array([0.0, 0.0, 1.0])

        @self.gui_center_view.on_click
        def _(event):
            client = event.client
            if client:
                center, scale = self._get_scene_center_and_scale()
                cam_quat = client.camera.wxyz
                with client.atomic():
                    client.camera.look_at = center
                    client.camera.wxyz = cam_quat
                    client.camera.position = center + scale

        @self.gui_near.on_update
        def _(event):
            client = event.client
            if client:
                client.camera.near = self.gui_near.value

        @self.gui_far.on_update
        def _(event):
            client = event.client
            if client:
                client.camera.far = self.gui_far.value

        @self.gui_fov.on_update
        def _(event):
            client = event.client
            if client:
                client.camera.fov = self.gui_fov.value * np.pi / 180.0

        self.setup_viewport_control_gui()

    def _render_all(self):
        """Generates the Viser handles and centralized GUI."""
        for name, viz in self._visualizables.items():
            with self.server.add_gui_folder(name):
                viz.add_gui_controls(self.server)

            if viz.static:
                viz.render(self.server, f"/{name}", t=None)
            else:
                for t in range(self.num_frames):
                    frame_path = f"/{name}/{t}"
                    frame_node = self.server.add_frame(frame_path, show_axes=False)
                    viz.frame_nodes.append(frame_node)
                    if t < viz.get_data_length():
                        viz.render(self.server, f"{frame_path}/geo", t=t)

    def _get_scene_center_and_scale(self, sigma=2.0):
        all_points = []
        for viz in self._visualizables.values():
            all_points.append(viz.get_center())
        if not all_points:
            return np.zeros(3), 1.0
        all_points = np.stack(all_points, axis=0)
        center = np.mean(all_points, axis=0)
        std = np.std(all_points, axis=0)
        scale = np.max(std) * sigma
        return center, max(scale, 0.1)

    # ================================================================
    # Animation Loop
    # ================================================================

    def run(self):
        self._render_all()

        if self.num_frames == 0:
            print("No temporal data added. Running static server.")
            while True:
                time.sleep(1.0)

        with self.server.add_gui_folder("Playback"):
            self.gui_t = self.server.add_gui_slider("Frame", 0, self.num_frames - 1, 1, 0)
            self.gui_play = self.server.add_gui_checkbox("Playing", True)
            self.gui_fps = self.server.add_gui_slider("FPS", 1, 60, 1, 10)

        while True:
            if self.gui_play.value:
                new_t = (self.gui_t.value + 1) % self.num_frames
                self.gui_t.value = new_t

            current_t = self.gui_t.value

            # Update Visibility for Dynamic Elements
            for name, viz in self._visualizables.items():
                viz: Visualizable = viz
                if viz.static:
                    continue

                global_show = viz.gui_visible.value
                is_cumulative = viz.gui_mode.value
                for t, node in enumerate(viz.frame_nodes):
                    if not global_show:
                        node.visible = False
                        continue

                    if is_cumulative:
                        node.visible = t <= current_t
                    else:
                        node.visible = t == current_t

            time.sleep(1.0 / self.gui_fps.value)

    def lighting(self, add_manual=False):
        setup_scene_lighting(self.server, add_manual=add_manual)

    def add_grid(self, floor_height, xy_center=[0.0, 0.0]):
        x, y = xy_center
        grid = self.server.scene.add_grid("grid", width=20.0, height=20.0, position=np.array([x, y, floor_height]))
        return grid


def visualize_results(
    *,
    # Pred data
    pc_list=None,
    color_list=None,
    conf_list=None,
    intrinsics_list=None,
    extrinsics_list=None,
    verts_list=None,
    faces=None,
    skel_list=None,
    skel_bones=None,
    # GT data
    gt_static_pc=None,
    gt_extrinsics_list=None,
    gt_verts_list=None,
    gt_faces=None,
    gt_skel_list=None,
    gt_skel_bones=None,
    head_T=None,
    gt_head_T=None,
    port=8080,
):
    from utils.vis_utils import create_skeleton_mesh

    viewer = PointCloudViewer(port=port)
    if pc_list is not None:
        viewer.add_point_cloud("Pred Points", pc_list, colors=color_list, conf=conf_list, static=False)
    if extrinsics_list is not None:
        viewer.add_camera("Pred Camera", extrinsics_list, intrinsics=intrinsics_list, images=color_list, static=False)
        viewer.add_trajectory("Pred Camera Traj", extrinsics_list, color=(0, 0, 0))
    if verts_list is not None:
        viewer.add_mesh("Pred Mesh", verts_list, faces, static=False)
    if skel_list is not None:
        skel_verts, skel_faces = create_skeleton_mesh(skel_list, skel_bones)
        viewer.add_mesh("Pred Skeleton", skel_verts, faces=skel_faces, static=False)
    if head_T is not None:
        viewer.add_trajectory("Pred Head Traj", head_T, color=(0, 0, 0))

    if gt_static_pc is not None:
        viewer.add_point_cloud("GT Static Points", gt_static_pc, static=True)
    if gt_extrinsics_list is not None:
        viewer.add_trajectory("GT Camera Traj", gt_extrinsics_list, color=(0.5, 0.5, 0.5))
    if gt_verts_list is not None:
        viewer.add_mesh("GT Mesh", gt_verts_list, faces=gt_faces, color=(0.5, 0.5, 0.5), static=False)
    if gt_skel_list is not None:
        gt_skel_verts, gt_skel_faces = create_skeleton_mesh(gt_skel_list, gt_skel_bones)
        viewer.add_mesh("GT Skeleton", gt_skel_verts, faces=gt_skel_faces, color=(0.5, 0.5, 0.5), static=False)
    if gt_head_T is not None:
        viewer.add_trajectory("GT Head Traj", gt_head_T, color=(0.5, 0.5, 0.5))
    viewer.run()


if __name__ == "__main__":
    viewer = PointCloudViewer(port=8080)
    # Example usage
    # viewer.add_point_cloud("Input Cloud", ...)
    # viewer.run()
