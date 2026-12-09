import argparse, json
from pathlib import Path
import imageio.v2 as iio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

def draw_plot(draw, box, times, series, cur_idx, ymax, title, unit, font_sm):
    x0, y0, x1, y1 = box
    draw.rectangle((x0, y0, x1, y1), fill=(15, 19, 26, 220), outline=(90, 105, 125))
    draw.text((x0 + 8, y0 + 4), title, font=font_sm, fill=(230, 235, 245))
    px0, py0, px1, py1 = x0 + 42, y0 + 24, x1 - 12, y1 - 20
    draw.rectangle((px0, py0, px1, py1), outline=(70, 82, 100))
    # horizontal grid
    for frac in (0.0, 0.5, 1.0):
        yy = int(py1 - frac * (py1 - py0))
        draw.line((px0, yy, px1, yy), fill=(45, 55, 70), width=1)
        val = frac * ymax
        draw.text((x0 + 4, yy - 7), f"{val:.1f}", font=font_sm, fill=(170, 180, 195))
    t_max = max(times[-1], 1e-6)
    for label, vals, color in series:
        pts = []
        for i in range(0, len(times), max(1, len(times)//300)):
            xx = int(px0 + (times[i] / t_max) * (px1 - px0))
            yy = int(py1 - np.clip(vals[i] / ymax, 0.0, 1.0) * (py1 - py0))
            pts.append((xx, yy))
        if len(pts) >= 2:
            draw.line(pts, fill=color, width=2)
    # current time cursor
    cx = int(px0 + (times[cur_idx] / t_max) * (px1 - px0))
    draw.line((cx, py0, cx, py1), fill=(255, 255, 255), width=2)
    # legend
    lx = px0 + 6
    for label, vals, color in series:
        draw.rectangle((lx, y1 - 15, lx + 10, y1 - 7), fill=color)
        draw.text((lx + 14, y1 - 18), f"{label}: {vals[cur_idx]:.2f}{unit}", font=font_sm, fill=color)
        lx += 135

def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    args = p.parse_args()
    src = args.run.resolve()
    trace = json.loads((src / "trace.json").read_text())
    rep_h = json.loads((src / "hand_view/replay_report.json").read_text())
    rep_v = json.loads((src / "vessel_view/replay_report.json").read_text())
    fps = rep_h["fps"]
    n_frames = min(rep_h["frames"], rep_v["frames"])
    cfg = json.loads((src / "config.json").read_text())
    step = max(1, round(cfg["control_hz"] / fps))
    indices = np.arange(0, len(trace), step)[:n_frames]

    times = np.array([r["time_s"] for r in trace])
    f_tot = np.array([r.get("hand_contact_mean_force_N", 0.0) for r in trace])
    f1 = np.array([r.get("hand_finger1_force_N", 0.0) for r in trace])
    f2 = np.array([r.get("hand_finger2_force_N", 0.0) for r in trace])
    tool_deg = np.rad2deg([r.get("tool_rotation_from_hold_rad", 0.0) for r in trace])
    clamp_deg = np.rad2deg([r.get("wire_clamp_spin_rad", 0.0) for r in trace])
    tip_deg = np.rad2deg([r.get("wire_tip_spin_rad", 0.0) for r in trace])

    f_ymax = max(2.0, float(np.ceil(np.percentile(f_tot, 99.5) * 2) / 2))
    a_ymax = 70.0

    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    font_reg = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    font = ImageFont.truetype(font_path, 17) if Path(font_path).exists() else ImageFont.load_default()
    font_sm = ImageFont.truetype(font_reg, 13) if Path(font_reg).exists() else ImageFont.load_default()

    rh = iio.get_reader(str(src / "hand_view/hand_motion.mp4"))
    rv = iio.get_reader(str(src / "vessel_view/wire_vessel.mp4"))
    out_mp4 = src / "hand_force_and_tip_60deg.mp4"
    out_png = src / "hand_force_and_tip_60deg_final.png"

    try:
        with iio.get_writer(str(out_mp4), fps=fps, codec="libx264", quality=8, macro_block_size=2) as writer:
            for k, tidx in enumerate(indices):
                im_h = Image.fromarray(rh.get_data(k))
                im_v = Image.fromarray(rv.get_data(k))
                W, H = im_h.width, im_h.height
                canvas = Image.new("RGB", (W * 2, H), (18, 22, 29))
                canvas.paste(im_h, (0, 0))
                canvas.paste(im_v, (W, 0))
                draw = ImageDraw.Draw(canvas, "RGBA")
                row = trace[tidx]
                phase = row.get("hand_phase", row["phase"])
                stroke = row.get("hand_stroke", 0)

                # Clean unified header bars
                draw.rectangle((0, 0, W * 2, 62), fill=(18, 22, 29, 245))
                draw.line((W, 0, W, H), fill=(100, 115, 135), width=2)

                # Left header: Hand-to-Torquer Force
                draw.text((12, 6), f"LEFT: HAND -> TORQUER FORCE | Stroke {stroke} ({phase}) | t = {row['time_s']:.2f} s", font=font, fill=(255, 255, 255))
                draw.text((12, 33), f"Total: {f_tot[tidx]:.3f} N  |  Thumb F1: {f1[tidx]:.3f} N  |  Index F2: {f2[tidx]:.3f} N", font=font, fill=(100, 220, 255))

                # Right header: Guidewire Tip Motion
                draw.text((W + 12, 6), f"RIGHT: GUIDEWIRE TIP MOTION | 60-deg Multi-Stroke Rotation", font=font, fill=(255, 255, 255))
                draw.text((W + 12, 33), f"Torquer: {tool_deg[tidx]:+.1f} deg  |  Clamp: {clamp_deg[tidx]:+.1f} deg  |  Tip Spin: {tip_deg[tidx]:+.1f} deg", font=font, fill=(255, 210, 100))

                # Bottom plots
                draw_plot(draw, (12, H - 132, W - 12, H - 10), times, [
                    ("Total", f_tot, (80, 220, 255)),
                    ("Thumb", f1, (120, 255, 140)),
                    ("Index", f2, (255, 150, 100)),
                ], tidx, f_ymax, "Hand-to-Torquer Contact Force (N)", "N", font_sm)

                draw_plot(draw, (W + 12, H - 132, W * 2 - 12, H - 10), times, [
                    ("Torquer", tool_deg, (255, 210, 90)),
                    ("Clamp", clamp_deg, (120, 220, 255)),
                    ("Tip", tip_deg, (255, 110, 110)),
                ], tidx, a_ymax, "Rotation Angle Transmission (deg)", "deg", font_sm)

                arr = np.asarray(canvas)
                writer.append_data(arr)
                if k == len(indices) - 1:
                    canvas.save(out_png)
    finally:
        rh.close(); rv.close()
    print("COMPOSED_VIDEO:", out_mp4)
    print("FINAL_FRAME:", out_png)

if __name__ == "__main__":
    main()
