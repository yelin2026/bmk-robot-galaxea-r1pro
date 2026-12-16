"""Another table / another start for a finished serve design: the microwave part (open, close, grasp stance, postures) is
taken from a serve_design result as it is, only the place stance and the base routes are solved again.
usage: serve_table.py base.json tab.json --start x y yaw --out serve_x.json [--box x0 x1 y0 y1] (where the base may stand)"""
import argparse, json, math, time
from multiprocessing import Pool
import serve_design as SD
from serve_design import OC, SP


def turn(rt):
    """largest heading change from the start over the whole tour (deg): the base's yaw joint stops at +-360"""
    a = m = 0.
    for n in ("start>hub", "hub>open", "open>hub", "hub>close", "close>hub", "hub>grasp", "grasp>place"):
        for p, q in zip(rt[n]["pts"], rt[n]["pts"][1:]): a += (q[2] - p[2] + 180) % 360 - 180; m = max(m, abs(a))
    return m


def routes(d, A, B, q_ready, qr):
    """base routes between all stances (arm layer where the ready / carry posture sticks out), with the real postures checked"""
    N = SD.Nav(SD.E_.P); rt = {}; hub, S1, S2, start = d["hub"], d["open"]["stance"], d["close"]["stance"], d["start"]
    lerp = lambda p, q, n: [[p[j] + ((q[j] - p[j]) if j < 2 else (q[j] - p[j] + 180) % 360 - 180) * u / n for j in range(3)] for u in range(n + 1)]
    fine = lambda P_: [q for p, r in zip(P_, P_[1:]) for q in lerp(p, r, max(2, int(max(math.dist(p[:2], r[:2]) / .03, abs(p[2] - r[2]) / 4))))]
    P_ = OC.Path(SD.ROB, qr, OC.tool(OC.READY, OC.down(OC.JAW0))); P_.line(OC.tool(SD.CARRY, OC.down(OC.JAW0))); qc = {k: P_.q[k] for k in P_.keys}
    for n, x, y, q, arm in (("start>hub", start, hub, q_ready, 1), ("hub>open", hub, S1, d["open"]["q0"], 0), ("open>hub", S1, hub, d["open"]["q0"], 0), ("hub>close", hub, S2, d["close"]["q0"], 0),
                            ("close>hub", S2, hub, q_ready, 0), ("hub>grasp", hub, A["stance"], q_ready, 1), ("grasp>place", A["stance"], B["stance"], qc, 1)):
        if n in d.get("routes", {}) and n not in ("start>hub", "grasp>place"): rt[n] = d["routes"][n]; continue
        N.layer(bool(arm)); r = rt[n] = next((z for z in (N.route(x, y, nd) for nd in (.14, .11, .08)) if z), None)
        print("route", n, r and (r["len"], r["pts"]), "| real posture", r and min(SD.worst([q], s_) for s_ in fine(r["pts"])), "base", r and round(min(SD.E_.base_free(s_) for s_ in fine(r["pts"])), 3), flush=True)
    if turn(rt) > 320:                                    # wound up: take the first leg the other way round
        N.layer(True); u = (hub[2] - start[2] + 180) % 360 - 180; r = next((z for z in (N.route(start, hub, nd, start[2] + u / 2 + 180) for nd in (.14, .11, .08)) if z), None)
        if r: rt["start>hub"] = r; print("route start>hub, other way round", r["len"], r["pts"], "| real posture", min(SD.worst([q_ready], s_) for s_ in fine(r["pts"])), "base", round(min(SD.E_.base_free(s_) for s_ in fine(r["pts"])), 3))
    print("largest turn from the start", round(turn(rt), 1), "deg", "TOO MUCH" if turn(rt) > 340 else "")
    return rt


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("base"); ap.add_argument("table"); ap.add_argument("--out", required=True); ap.add_argument("--start", type=float, nargs=3)
    ap.add_argument("--box", type=float, nargs=4, default=[-9, 9, -9, 9]); a = ap.parse_args(); t0 = time.time(); SD.init()
    d, tb = json.load(open(a.base)), json.load(open(a.table)); q_ready = d["q_ready"]; qr = dict(SD.ROB.q_rest, **q_ready)
    if a.start: d["start"] = a.start
    print("start: base", round(SD.E_.base_free(d["start"]), 3), "robot", SD.worst([q_ready], d["start"]))
    x0, x1, y0, y1 = a.box; seen, js = set(), []
    for c in tb["cands"]:
        s = tuple(c["stance"])
        if c["mode"] == "down" and c["clear"][0] > .02 and c["base_free"] > .08 and s not in seen and x0 < s[0] < x1 and y0 < s[1] < y1: seen.add(s); js.append(("place", 0, qr, c["stance"], c["target"], tb["top"]))
    with Pool(20, SD.init) as p: R = [r for r in p.imap_unordered(SD.half, js, 2) if r]
    R.sort(key=lambda r: -min(r["clear"][0], .05) - .2 * min(r["base"], .25)); print("place stances", len(js), "solved", len(R), [(r["stance"], r["target"], r["clear"], r["base"]) for r in R[:6]], flush=True)
    d["place"] = R[0]; d["routes"] = routes(d, d["grasp"], R[0], q_ready, qr)
    json.dump(d, open(a.out, "w"), indent=1); print("saved", a.out, round(time.time() - t0), "s")
