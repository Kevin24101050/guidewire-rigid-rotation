from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[2]
def load_assets():
    data=json.loads((ROOT/'configs/assets.json').read_text())
    return {k:ROOT/v for k,v in data.items()}
def open_scene(scene, app):
    import omni.usd
    context=omni.usd.get_context()
    context.open_stage(str(scene))
    for _ in range(1000):
        app.update()
        if context.get_stage_loading_status()[2]==0:break
    else:raise RuntimeError('USD stage loading did not complete')
    stage=context.get_stage()
    # Runtime changes belong to an anonymous session layer, never source USD.
    stage.SetEditTarget(stage.GetSessionLayer())
    return stage
