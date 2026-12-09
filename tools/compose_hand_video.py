"""Combine two Isaac RTX replays of the same recorded hand/wire trajectory."""
import argparse
import hashlib
import json
from pathlib import Path
import imageio.v2 as iio
import numpy as np
from PIL import Image


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    args=parser.parse_args();source=args.run.resolve()
    reports=[json.loads((source/view/'replay_report.json').read_text()) for view in ['hand_view','vessel_view']]
    expected=hashlib.sha256((source/'states.npz').read_bytes()).hexdigest()
    robot_hash=hashlib.sha256((source/'robot_states.npz').read_bytes()).hexdigest()
    for r in reports:
        if r['physics_advanced'] or r['source_states_sha256']!=expected or r.get('source_robot_states_sha256')!=robot_hash:
            raise ValueError('Both views must replay the same authoritative wire and robot states without advancing physics')
    if reports[0]['frames']!=reports[1]['frames'] or reports[0]['fps']!=reports[1]['fps']:
        raise ValueError('Replay times must match')
    readers=[iio.get_reader(str(source/view/name)) for view,name in [('hand_view','hand_motion.mp4'),('vessel_view','wire_vessel.mp4')]]
    output=source/'hand_rotation_demo.mp4'
    try:
        with iio.get_writer(str(output),fps=reports[0]['fps'],codec='libx264',quality=8,macro_block_size=2) as writer:
            for index in range(reports[0]['frames']):
                pixels=np.concatenate([r.get_data(index) for r in readers],axis=1)
                writer.append_data(pixels)
                if index==reports[0]['frames']-1:Image.fromarray(pixels).save(source/'hand_rotation_demo.png')
    finally:
        for r in readers:r.close()
    result=dict(frames=reports[0]['frames'],fps=reports[0]['fps'],physics_advanced=False,
        source_states_sha256=expected,source_robot_states_sha256=robot_hash,
        panels=['Recorded actual robot/tool motion','Same recorded wire in vessel'])
    (source/'hand_rotation_video.json').write_text(json.dumps(result,indent=2))
    print(output)


if __name__=='__main__':main()
