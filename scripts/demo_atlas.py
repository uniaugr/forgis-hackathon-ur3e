"""Full offline demo with oracle picking, synthetic paired cameras and the branch's OpenCV atlas."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from collections import Counter

import cv2
import numpy as np

import demo_pipeline_video as demo
import kitting_pipeline as kp
from atlas_inspector import AtlasInspector, CAMERAS
from demo_scramble import SimScramble

RECIPE = "3 blue, 1 black, 1 beige"
HOUSING = {"blue": (206, 119, 29), "black": (53, 47, 42), "beige": (138, 191, 219)}


def camera_frame(color, view, broken=False, seed=None):
    """Render a slotted screw on the front and a rail foot on the back, in BGR."""
    im = np.full((160, 256, 3), (224, 229, 232), np.uint8)
    base = np.array(HOUSING[color])
    light = np.minimum(base + 35, 255).tolist()
    dark = (base * 0.54).astype(int).tolist()
    def rect(x, y, w, h, fill):
        cv2.rectangle(im, (x, y), (x+w-1, y+h-1), fill, -1)
    for x in (4, 219):
        rect(x, 58, 33, 54, (82, 85, 86))
        rect(x, 61, 33, 6, (121, 126, 127))
    rect(34, 20, 188, 107, dark)
    rect(37, 23, 182, 99, base.tolist())
    rect(37, 23, 182, 4, light)
    for x in (48, 58, 68, 192, 202):
        rect(x, 32, 5, 48, dark)
        rect(x+4, 32, 2, 48, light)
    rect(46, 89, 68, 23, dark)
    for x in (51, 72, 93):
        rect(x, 94, 15, 12, (26, 27, 28))
    rect(84, 37, 28, 38, light)
    rect(89, 42, 18, 27, dark)
    rect(94, 46, 8, 19, (45, 152, 217))
    if view == "front":
        for x in (65, 155):
            rect(x, 126, 30, 14, dark)
        cv2.circle(im, (155, 69), 29, tuple(dark), -1)
        cv2.circle(im, (155, 69), 23, (21, 22, 29), -1)
        if not broken:
            cv2.circle(im, (155, 69), 20, (144, 153, 159), -1)
            cv2.circle(im, (155, 69), 16, (213, 219, 224), -1)
            cv2.line(im, (144, 80), (166, 58), (47, 53, 58), 5)
    else:
        for x in range(128, 184, 10):
            rect(x, 42, 6, 53, dark)
        rect(57, 125, 34, 21, dark)
        if not broken:
            rect(151, 125, 34, 21, dark)
            rect(145, 139, 40, 7, dark)
    if seed is not None:
        rng = np.random.default_rng(seed)
        dx, dy = rng.integers(-5, 6, 2)
        im = cv2.warpAffine(im, np.float32([[1, 0, dx], [0, 1, dy]]), (256, 160), borderMode=cv2.BORDER_REPLICATE)
        im = np.clip(im.astype(float) + rng.uniform(-6, 6) + rng.normal(0, 2, im.shape), 0, 255).astype(np.uint8)
    return im


def fixtures(root):
    for color in HOUSING:
        folder = root / color
        folder.mkdir(parents=True, exist_ok=True)
        atlas = {}
        for view in CAMERAS:
            name = view + ".png"
            cv2.imwrite(str(folder / name), camera_frame(color, view))
            front = view == "front"
            region = dict(name="screw" if front else "rail foot", method="difference", threshold=0.20,
                          rect=[132, 46, 46, 46] if front else [141, 122, 50, 28], pixel_threshold=35)
            atlas[view] = dict(reference=name, anchor=[40, 29, 76, 85], min_alignment=0.85,
                               max_shift_px=10, regions=[region])
        (folder / "config.json").write_text(json.dumps({"atlas": atlas}, indent=2))


class PairedCamera:
    def __init__(self, world):
        self.world = world

    def image(self, camera):
        piece = self.world.held
        front = camera == "cam2"
        missing = piece.defective and front == (piece.color == "blue")
        frame = camera_frame(piece.color, "front" if front else "back", missing, piece.id * 2 + int(front))
        return cv2.imencode(".jpg", frame)[1].tobytes()


class RecordedAtlas(AtlasInspector):
    def __init__(self, world, rec, folder):
        super().__init__(PairedCamera(world), folder / "references", folder / "inspection")
        self.rec, self.views = rec, []

    def inspect(self, expected_color, needed):
        verdict = super().inspect(expected_color, needed)
        self.views.append((self.rec.t, self.records[-1]))
        self.rec.add([self.rec.segments[-1].path[-1]], 5, "atlas")
        return verdict


class VideoLog(kp.EventLog):
    def __init__(self, folder, rec):
        super().__init__(folder, clock=rec.clock, echo=False)
        self.rec = rec

    def status(self, **data):
        super().status(**data)
        self.rec.phases.append((self.rec.t, data["phase"], data))


def run_demo(folder):
    st, rec = demo.demo_stations(), demo.Recorder()
    world = demo.World(st, 3)
    # Stage both beige parts outside the normal pick reach. Reserve the nearer drag lane.
    beige = [p for p in world.pieces if p.color == "beige"]
    positions = [world.crate + offset for offset in ([0.05, -0.04], [0.09, -0.14])]
    for p, xy in zip(beige, positions):
        p.xy = xy
    rng = np.random.default_rng(32)
    for p in world.pieces:
        if p.color == "beige":
            continue
        for _ in range(500):
            xy = world.crate + rng.uniform([-0.09, -0.14], [0.09, 0.14])
            if (np.linalg.norm(xy-world.crate) > 0.055 and
                    all(np.linalg.norm(xy-x) > 0.043 for x in positions)):
                positions.append(xy)
                p.xy = xy
                break
        else:
            raise RuntimeError("could not stage demo")
    cell = demo.RecCell(demo.HOME, crate_xy=world.crate, world=world, rec=rec)
    arm = kp.Arm(cell, st, kp.SafetyLimits())
    world.mark_defects(arm, world.defects)
    fixtures(folder / "references")
    atlas = RecordedAtlas(world, rec, folder)
    log = VideoLog(folder, rec)
    run = kp.KittingRun(arm, demo.OraclePicker(arm, world, rec), atlas, kp.parse_instruction(RECIPE),
                        log=log, clock=rec.clock, scenes=demo.OracleScenes(world, rec))
    run.scrambler = SimScramble(arm, run.remaining, log)
    try:
        result = run.run()
    finally:
        log.close()
    rec.add([cell.q], 9, "end")
    actual = Counter(p.color for p in world.pieces if p.state == "kit")
    if (not result.success or actual != run.need or result.kit != actual or
            any(p.defective != (p.state == "reject") for p in world.pieces if p.state in ("kit", "reject"))
            or result.rejected != {"blue": 1, "black": 1} or len(rec.drags) != 1):
        raise RuntimeError(f"Demo outcome mismatch: {result}, scrambles={len(rec.drags)}")
    return st, world, rec, atlas, result


def render(st, world, rec, atlas, result, folder, fps=24):
    from PIL import Image, ImageDraw, ImageFont
    from functools import lru_cache
    import imageio_ffmpeg

    @lru_cache(None)
    def font(size, bold):
        for name in (f"/System/Library/Fonts/Supplemental/Arial{' Bold' if bold else ''}.ttf",
                     "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"):
            try:
                return ImageFont.truetype(name, size)
            except OSError:
                pass
        return ImageFont.load_default(size=size)

    ink, dim, green, red, gold = "#142843", "#556981", "#007963", "#bd373a", "#a55d04"
    colors = dict(blue="#2879d5", black="#293446", beige="#ddbc80")
    base = Image.new("RGB", (1440, 900), "#edf2f6")
    draw = ImageDraw.Draw(base)

    def label(x, y, text, size=19, fill=ink, bold=False, anchor="lt"):
        draw.text((x, y), text, fill, font=font(size, bold), anchor=anchor)

    def panel(box, fill="white"):
        draw.rounded_rectangle(box, 18, fill=fill)

    def xy(p):
        return (141+900*p[0], 242-900*p[1])

    def side(p):
        return (235+280*p[0], 861-280*p[2])

    label(40, 27, "UR3   /   Closed-loop kitting", 33, ink, True)
    label(1400, 36, "SIMULATION     /     Oracle VLA     +     OpenCV atlas", 20, dim, True, "rt")
    for box in [(36, 90, 763, 650), (36, 668, 763, 878), (783, 90, 1404, 294),
                (783, 312, 1404, 670), (783, 688, 1404, 878)]:
        panel(box)
    label(61, 114, "01    TOP VIEW", 17, dim, True)
    label(61, 694, "02    SIDE VIEW", 17, dim, True)
    label(810, 114, "03    KIT PROGRESS", 17, dim, True)
    label(810, 336, "04    TWO-VIEW ATLAS", 17, dim, True)
    label(810, 372, "Front   /   cam2", 18, ink, True)
    label(1100, 372, "Back   /   cam1", 18, ink, True)
    label(1375, 337, "Synthetic inputs", 16, dim, False, "rt")
    for i in range(12):
        x = 48 + i*62
        draw.line((x, 158, x, 631), "#eff3f7")
    for i in range(8):
        y = 162+i*65
        draw.line((53, y, 744, y), "#eff3f7")
    for name, pt, half, fill, edge in [
            ("SOURCE", world.crate, (0.118, 0.168), "#e1e6eb", "#8d9aaa"),
            ("KIT", world.kit, (0.049, 0.076), "#d7f5e9", green),
            ("REJECT", world.reject, (0.045, 0.049), "#ffe7e5", red)]:
        x, y = xy(pt)
        a, b = np.array(half)*930
        draw.rounded_rectangle((x-a, y-b, x+a, y+b), 9, fill, edge, 4)
        label(x, y-b-10, name, 15, edge if name != "SOURCE" else dim, True, "mb")
    for project in [xy, side]:
        x, y = project(st.inspect_xyz)
        draw.line((x-7, y-7, x+7, y+7), "#7c47bd", 3)
        draw.line((x+7, y-7, x-7, y+7), "#7c47bd", 3)
        label(x+12, y, "Check TCP", 15, "#7c47bd", True, "lm")
    draw.line((65, 862, 732, 862), "#93a5b5", 2)
    for i, color in enumerate(kp.COLORS):
        y = 159 + i*42
        draw.rounded_rectangle((811, y, 834, y+22), 5, colors[color])
        label(848, y+1, color.title(), 21, ink, True)
    need = kp.parse_instruction(RECIPE)
    events = [json.loads(row) for row in (folder / "events.jsonl").read_text().splitlines()]
    pairs = []
    for ts, (path, data) in atlas.views:
        images = []
        for view, details in data["views"].items():
            im = Image.open(path / (view+".jpg")).convert("RGB")
            region = details["regions"][0]
            dx, dy = details["alignment"]["offset_px"]
            x, y, w, h = atlas.atlases[data["color"]][0][view]["regions"][0]["rect"]
            color = red if region["is_broken"] else green
            ImageDraw.Draw(im).rectangle((x+dx, y+dy, x+dx+w, y+dy+h), outline=color, width=3)
            images.append((im, region, color))
        pairs.append((ts, (images, data)))
    out = folder / "atlas_demo.mp4"
    writer = imageio_ffmpeg.write_frames(str(out), base.size, fps=fps, codec="libx264", quality=8,
                                         macro_block_size=1, output_params=["-movflags", "+faststart"])
    writer.send(None)
    t = 0.
    frames = 0
    try:
        while t < rec.t:
            frame = base.copy()
            draw = ImageDraw.Draw(frame)
            q, seg = demo.q_at(rec, t)
            pts, tip = demo.arm_points(q)
            phase, info = demo.phase_at(rec, t)
            scramble = phase == "scramble"
            speed = 1 if scramble else (3 if seg.label == "atlas" else 5)
            label(737, 114, f"{t:05.1f} s     /     {speed}x", 18, dim, True, "rt")
            if scramble:
                _, start, end, old, new = rec.drags[0]
                draw.line([xy(old), xy(new)], "#e07a08", 6)
                label(565, 228, "50 mm inward", 18, gold, True)
            for p in world.pieces:
                if p.t_pick <= t < p.t_drop:
                    continue
                pos = p.rest_xy if p.t_drop <= t else p.xy
                for pid, start, end, old, new in rec.drags:
                    if pid == p.id and t < end:
                        pos = old+(new-old)*np.clip((t-start)/(end-start), 0, 1)
                x, y = xy(pos)
                draw.rounded_rectangle((x-15, y-10, x+15, y+10), 4, colors[p.color], "white", 2)
                draw.line((x-6, y-5, x-6, y+5), "white", 2)
            for project, width in [(xy, 15), (side, 9)]:
                chain = [project(p) for p in np.vstack([pts, tip])]
                draw.line(chain, "#67819c", width, "curve")
                for x, y in chain[:-1]:
                    r = width*0.7
                    draw.ellipse((x-r, y-r, x+r, y+r), "#c4d4e2", ink, 2)
                x, y = chain[-1]
                draw.ellipse((x-6, y-6, x+6, y+6), "#f38d26", ink)
            x, y = xy(tip)
            held = next((p for p in world.pieces if p.t_pick <= t < p.t_drop), None)
            if held:
                draw.rounded_rectangle((x-15, y-10, x+15, y+10), 3, colors[held.color], "white", 2)
            closed = [s.label for s in rec.segments if s.t0 <= t and s.label.startswith("grip ")]
            gap = 5 if closed and closed[-1] == "grip close" and not held else (18 if held else 24)
            for sign in [-1, 1]:
                xx = x + sign*gap
                draw.rounded_rectangle((xx-3, y-14, xx+3, y+14), 2, ink)
            label(727, 713, "TCP height", 17, dim, False, "rt")
            label(727, 745, f"{tip[2]*1000:.0f} mm", 27, ink, True, "rt")
            label(727, 801, "Jaws closed" if gap < 24 else "Jaws open", 18, gold if scramble else dim, True, "rt")
            counts = demo.kit_counts_at(world, t)
            for i, c in enumerate(kp.COLORS):
                y = 159+i*42
                for j in range(need[c]):
                    x = 970+36*j
                    draw.rounded_rectangle((x, y, x+27, y+21), 4, colors[c] if j < counts[c] else "#e7edf2")
                label(1100, y, f"{counts[c]} / {need[c]}", 20, ink, True)
            rejects = sum(p.state == "reject" and p.t_drop <= t for p in world.pieces)
            label(1372, 158, f"{sum(counts.values())} / 5", 40, green, True, "rt")
            label(1372, 230, f"{rejects} rejected", 20, red, True, "rt")
            last = demo.latest(pairs, t)
            if last:
                images, data = last
                for x, (im, region, col) in zip((810, 1100), images):
                    frame.paste(im, (x, 403))
                    label(x, 578, f"{region['name'].title()}    {region['score']:.0%} changed", 17, col, True)
                col = red if data["decision"] == "broken" else green
                label(810, 624, f"Latest   /   {data['color'].title()}   /   {data['decision'].upper()}", 21, col, True)
                label(1375, 627, "Limit 20%", 17, dim, False, "rt")
            else:
                label(1094, 489, "Waiting for the first inspection", 21, dim, False, "mt")
            recent = [e for e in events if e["t"] <= t]
            attempts = sum(e["event"] == "pick" for e in recent)
            label(811, 713, "05    CURRENT ACTION", 17, dim, True)
            label(1374, 713, f"{attempts} attempt{'s' if attempts != 1 else ''}", 17, dim, True, "rt")
            title = {"done": "Kit complete", "hover": "Return to source hover", "inspect": "Move to inspection TCP",
                     "place_kit": "Release into kit", "place_reject": "Release into reject bin",
                     "observe": "Observe the source", "pick": "Oracle VLA pick", "scramble": "Scramble beige"}.get(phase, phase.title())
            if seg.label == "atlas":
                title = "Compare both views"
            label(811, 750, title, 30, green if phase == "done" else ink, True)
            detail = "Observe   /   Pick   /   Inspect   /   Route"
            if scramble:
                detail = "Close empty jaws, drag inward, then reopen at hover."
                if seg.label == "grip close":
                    title = "Close empty gripper"
                elif seg.label == "grip open":
                    title = "Reopen at hover"
                elif start <= t <= end:
                    title = "Drag 50 mm inward"
            elif phase == "done":
                detail = "3 blue, 1 black, 1 beige   /   2 defects replaced"
            elif recent:
                e = next((e for e in reversed(recent) if e["event"] in ("pick", "choose", "inspect", "placed", "scramble")), None)
                if e:
                    kind = e["event"]
                    if kind == "pick":
                        detail = "Grip confirmed" if e["ok"] else "Beige out of reach. Reobserve before scrambling."
                    if kind == "choose":
                        detail = f"Requested colour: {e['color']}"
                    if kind == "inspect":
                        detail = f"Atlas decision: {e['decision']} the {e['color']} piece"
                    if kind == "placed":
                        detail = f"Released {e['color']} into {e['where']}"
                    if kind == "scramble":
                        detail = "Beige moved towards centre. Reobserve and retry."
            label(811, 811, detail, 19, dim)
            draw.rectangle((36, 890, 36+1368*t/rec.t, 897), green)
            writer.send(frame.tobytes())
            frames += 1
            t += speed / fps
    finally:
        writer.close()
    print(f"{out}: {frames} frames, {frames/fps:.1f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/atlas-demo"))
    args = parser.parse_args()
    from datetime import datetime
    folder = args.out / datetime.now().strftime("%Y%m%d-%H%M%S")
    st, world, rec, atlas, result = run_demo(folder)
    print(result, flush=True)
    render(st, world, rec, atlas, result, folder)
