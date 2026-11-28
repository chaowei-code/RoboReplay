"""Kinematic playback using MuJoCo, following GMR's forward/render pattern."""
import time
import numpy as np
import mujoco as mj


def play(robot, arrays, summary, speed=1., video=None):
    if not np.isfinite(speed) or speed <= 0:
        raise ValueError('speed must be positive and finite')
    if video:
        import imageio.v2 as imageio
        camera = mj.MjvCamera()
        mj.mjv_defaultFreeCamera(robot.model, camera)
        camera.lookat[:] = robot.world_base[:3, 3] + [0., 0., .9]
        camera.distance = 3.4
        camera.azimuth = 135
        camera.elevation = -15
        robot.model.vis.global_.offwidth = max(960, robot.model.vis.global_.offwidth)
        robot.model.vis.global_.offheight = max(720, robot.model.vis.global_.offheight)
        with mj.Renderer(robot.model, 720, 960) as renderer, imageio.get_writer(video, fps=30) as writer:
            t = arrays['time']
            for stamp in np.arange(0., t[-1], speed/30.):
                i = min(np.searchsorted(t, stamp), len(t)-1)
                robot.set_q(arrays['qpos'][i])
                renderer.update_scene(robot.data, camera=camera)
                writer.append_data(renderer.render())
        return
    import mujoco.viewer
    state = {'index': 0, 'paused': False}
    event_frames = sorted({max(0, e['start_frame']) for e in summary['events']})
    def key(code):
        if code == 32:
            state['paused'] = not state['paused']
        elif code in (262, 263):
            state['paused'] = True
            state['index'] = int(np.clip(state['index'] + (1 if code == 262 else -1), 0, len(arrays['time'])-1))
        elif code in (78, 80):
            choices = [i for i in event_frames if i > state['index']] if code == 78 else [i for i in event_frames if i < state['index']]
            if choices:
                state['index'] = min(choices) if code == 78 else max(choices)
                state['paused'] = True
    print('Space pause; left/right single frame; N/P next/previous event. Red=target, green=FK.')
    with mujoco.viewer.launch_passive(robot.model, robot.data, key_callback=key) as viewer:
        viewer.cam.lookat[:] = robot.world_base[:3, 3] + [0., 0., .9]
        viewer.cam.distance = 3.4
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -15
        while viewer.is_running():
            i = state['index']
            robot.set_q(arrays['qpos'][i])
            with viewer.lock():
                viewer.user_scn.ngeom = 0
                for poses, color in [(arrays['targets'][i], [1., .2, .2, 1.]), (arrays['actual'][i], [.2, 1., .2, 1.])]:
                    for pose in poses:
                        g = viewer.user_scn.geoms[viewer.user_scn.ngeom]
                        mj.mjv_initGeom(g, mj.mjtGeom.mjGEOM_SPHERE, [.012]*3, pose[:3, 3], np.eye(3).ravel(), color)
                        g.label = f"{i} {arrays['phase'][i]} {arrays['time'][i]:.2f}s"
                        viewer.user_scn.ngeom += 1
            viewer.sync()
            time.sleep(1./summary['execution']['prepared_metadata']['target_hz']/speed)
            if not state['paused']:
                if i+1 == len(arrays['time']):
                    state['paused'] = True
                else:
                    state['index'] = i+1
