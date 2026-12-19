"""Evaluation package of a Galaxea R1 Pro + Wuji Hand 2.2 BMK (robot.preset r1pro; copy of g1_export.py): one package per task, layouts whose reference solution
succeeded in tools/r1_accept.py (artifacts/r1_accept/report.json), in L order, at most --max-layouts.

    PYTHONPATH=robots/galaxea_r1pro .venv/bin/python -m bmk_robot_galaxea_r1pro.r1pro_export projects/galax_nav.yaml [--task nav_straight] [--max-layouts 5] [--dest DIR]

Package eval_package_<project>__<task_id>/ (format bmkgen-eval-r1pro/1):
  repo/configs/bmkgen/<project>__<task_id>/manifest.json   one entry per layout: task, task_id, layout, template, spec,
                                                         contract (relative to the evaluate_sim_bmk checkout), bindings,
                                                         robot start, scene_usd (relative to the assets root),
                                                         t_max_steps, control_hz, instruction(_zh), platform r1pro_wuji,
                                                         base, ref (reference-solution result), plan (ref/plans/...)
  repo/configs/bmkgen/<project>__<task_id>/cards/<task_id>.yaml, contract.yaml
  genie_sim_assets/<out rel>/r1pro_tasks/...                 task USDs + the layers they reference inside the out dir
                                                         (objects layer, scene wrappers, s0 layers)
  ref/plans/<task>.json                                  reference-solution plans (bmk_robot_galaxea_r1pro/oracle_server.py --plan)
  BMK_PACKAGE.json, README.md, SHA256SUMS
evaluate_sim_bmk runs a layout with tools/r1pro/run_episode.py --scene /geniesim_assets/<scene_usd> (branch r1pro-runner,
also copied into repo/) with BMK_SPEC / BMK_BINDINGS / BMK_CONTRACT from the manifest;
the reference solution with generative-sim-bmk tools/r1pro_episode.sh <manifest_r1pro.json> <task> ...
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import tarfile
import time
from pathlib import Path

from bmkgen.export_eval import _Closure, _code_version, _roots, _sha

FORMAT = "bmkgen-eval-r1pro/1"


class _ClosureWithAssets(_Closure):
    """also the project's own copies of assets and scenes (<assets>/bmkgen_out/_assets, _scenes): no evaluating machine
    has them. The whole folder of a referenced file goes along (textures, MDL, binary USD), backups and templates not"""

    def add(self, p, referrer: str = ""):
        q = Path(os.path.normpath(str(p)))
        own = [self.assets / "bmkgen_out" / d for d in ("_assets", "_scenes")]
        if any(q.is_relative_to(r) for r in own) and q.is_file():
            new = q not in self.inside
            for f in sorted(q.parent.rglob("*")):
                if f.is_file() and not any(x.startswith("_bak") for x in f.relative_to(q.parent).parts) and "_fluid_tpl" not in f.name:
                    self.inside[f] = None
            self.inside[q] = None
            if new and q.suffix == ".usda":
                self.scan(q)
            return
        return super().add(p, referrer)


def _with_folders(outside) -> set:
    """base assets by the folder they need: a scan's folder (bmk/ and its splats), the robot's model folder"""
    out = set()
    for r in outside:
        m = re.match(r"(simready/scenes/.+?)/bmk\w*/", r)      # the scan's whole folder: the splats sit beside bmk/
        out.add(m.group(1) + "/" if m else r)
        if r.startswith("robot/galaxea_r1pro/"):
            out.add("robot/galaxea_r1pro/r1pro/")
    return out


def build(project_path: str, task_id: str, max_layouts: int = 5, dest: str = "", log=print) -> dict:
    from bmkgen.pipeline import Ctx, Project
    p = Project.load(project_path)
    ctx = Ctx(p, llm_enabled=False)
    out = ctx.out
    assets, _ = _roots(p)
    man = [e for e in json.loads((out / "manifest_r1pro.json").read_text()) if e["task_id"] == task_id]
    rep = json.loads((out / "artifacts" / "r1_accept" / "report.json").read_text())[task_id]
    layouts = rep["accepted_layouts"][:max_layouts]
    if not layouts:
        raise RuntimeError(f"{p.name} {task_id}: no layout with a successful reference solution")
    name = f"{p.name}__{task_id}"
    root = Path(dest) / f"eval_package_{name}" if dest else out / "eval_package" / f"eval_package_{name}"
    if root.exists():
        shutil.rmtree(root)
    rel = Path("configs") / "bmkgen" / name
    pdir = root / "repo" / rel
    (pdir / "cards").mkdir(parents=True)
    (root / "ref" / "plans").mkdir(parents=True)
    shutil.copy2(out / "contract.yaml", pdir / "contract.yaml")
    clo = _ClosureWithAssets(assets, out)
    entries = []
    for e in man:
        if e["layout"] not in layouts:
            continue
        card = Path(e["spec"])
        shutil.copy2(card, pdir / "cards" / f"{task_id}.yaml")
        clo.add(assets / e["scene_usd"], e["task"])
        for o in e.get("objects") or []:
            if o.get("usd"):
                clo.add(clo.host(o["usd"], out), e["task"])
        shutil.copy2(e["plan"], root / "ref" / "plans" / f"{e['task']}.json")
        lr = rep["layouts"][e["layout"]]
        ok_runs = [r for r in lr["runs"] if r.get("success")]
        entries.append({
            "task": e["task"], "task_id": task_id, "layout": e["layout"], "template": e["template"],
            "card_id": e.get("card_id"), "spec": str(rel / "cards" / f"{task_id}.yaml"), "contract": str(rel / "contract.yaml"),
            "platform": e["platform"], "base": e.get("base", "holonomic"), "bindings": e["bindings"], "robot": e["robot"], "arm": e["arm"],
            # the runner's end effector config (run_episode.py --hand-cfg); manifests before 12-08 evening: Wuji
            "end_effector": e.get("end_effector", "wuji_hand"), "hand_cfg": e.get("hand_cfg", "configs/r1pro_hand.json"),
            "video_cams": e.get("video_cams"),
            "instruction": e["instruction"], "instruction_zh": e.get("instruction_zh"), "scene_usd": e["scene_usd"],
            "t_max_steps": e["t_max_steps"], "control_hz": e["control_hz"], "physics_hz": e.get("physics_hz"),
            "objects": e.get("objects"), "plan": f"ref/plans/{e['task']}.json",
            "ref": {"ok": True, "tries": lr["tries"], "successes": lr["successes"],
                    "duration_s": round(float(ok_runs[0]["steps_used"]) / float(e["control_hz"]), 1) if ok_runs else None},
            "source": "generative-sim-bmk", "project": name})
    entries.sort(key=lambda x: int(x["layout"].lstrip("L").split("_")[0]))
    for f in clo.inside:
        d = root / "genie_sim_assets" / f.relative_to(clo.assets)
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, d)
    # runner / adapter / hand configs: R1_EVAL_CODE, else the evaluate_sim_bmk the site config names (bmk_repo)
    from bmkgen import sitecfg
    from . import r1pro as R1
    RUN_SRC = Path(os.environ.get("R1_EVAL_CODE") or sitecfg.get("paths.bmk_repo"))
    hand_cfg = R1.control()["hand"]["runner_cfg"]
    # the config the layouts were accepted with (two-hand tasks: configs/r1pro_gripper_both.json; under the one-hand config the
    # judge never sees the left gripper and every policy fails), the robot's default one alongside
    more = [hand_cfg] if entries[0]["hand_cfg"] != hand_cfg else []
    hand_cfg = entries[0]["hand_cfg"]
    for f in ("tools/r1pro/run_episode.py", "bmk/adapters/isaac_r1pro.py", "bmk/adapters/geniesim_signals.py", hand_cfg, *more):
        d = root / "repo" / f
        d.parent.mkdir(parents=True, exist_ok=True)
        if (RUN_SRC / f).exists():
            shutil.copy2(RUN_SRC / f, d)
        elif f == hand_cfg:                     # an evaluate_sim_bmk without the config: write it from this plugin
            R1.hand_module().write_runner_cfg(str(d))
        else:
            raise FileNotFoundError(f"{RUN_SRC / f}: set R1_EVAL_CODE to an evaluate_sim_bmk with the R1 Pro runner")
    # the judge hook files the episode depends on (12-16: gripper centre offset, contact reading), the video tool
    for f in ("bmk/adapters/geniesim_hook.py", "bmk/adapters/geniesim_signals.py", "tools/r1pro/make_video.py"):
        if (RUN_SRC / f).exists():
            (root / "repo" / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(RUN_SRC / f, root / "repo" / f)
    # every recorded successful reference run
    for e in entries:
        for i, r in enumerate(x for x in rep["layouts"][e["layout"]]["runs"] if x.get("success")):
            v = Path(str(r.get("run_dir") or "")) / "demo.mp4"
            if v.exists():
                (root / "ref" / "videos").mkdir(parents=True, exist_ok=True)
                shutil.copy2(v, root / "ref" / "videos" / f"{e['layout']}_demo{i + 1}.mp4")
    (pdir / "manifest.json").write_text(json.dumps(entries, indent=1, ensure_ascii=False))
    REPO = Path(__file__).resolve().parents[1]                 # this plugin repo
    import bmkgen
    CORE = Path(bmkgen.__file__).resolve().parents[1]          # the create_bmk checkout
    info = {"format": FORMAT, "project": name, "robot": (f"galaxea_r1pro + {'its right parallel gripper' if R1.EE == 'gripper' else 'wuji_hand2_2 right'} (holonomic "
                  f"base on virtual joints; {R1.usd_rel()})"), "end_effector": R1.EE, "hand_cfg": hand_cfg,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "manifest": str(rel / "manifest.json"),
            "task_id": task_id, "template": rep["template"], "layouts": [x["layout"] for x in entries],
            "ref_success": f"{len(entries)}/{len(entries)}",
            "ref_success_all_layouts": f"{rep['n_accepted']}/{rep['n_layouts']}",
            "null_policies": {k: {"ok": v["ok"], "end_reason": v.get("end_reason"), "failure_tags": v.get("failure_tags"),
                                  "layout": v.get("layout")} for k, v in rep["nulls"].items()},
            "card_validate": rep["validate"], "card_compile": rep["compile"], "t_max_s": rep.get("t_max_s"),
            "oracle_max_s": rep.get("oracle_max_s"),
            "runner": "evaluate_sim_bmk tools/r1pro/run_episode.py --scene /geniesim_assets/<scene_usd> (branch r1pro-runner; copy in repo/)",
            "generator": {"repo": "create_bmk", "commit": _code_version(CORE),
                          "plugin": {"repo": "bmk-robot-galaxea-r1pro", "commit": _code_version(REPO)}},
            "requires": sorted(_with_folders(clo.outside))}
    dirty = [n for n, d in (("create_bmk", CORE), ("bmk-robot-galaxea-r1pro", REPO), ("evaluate_sim_bmk", RUN_SRC))
             if subprocess.run(["git", "-C", str(d), "status", "--porcelain", "-uno"], capture_output=True, text=True).stdout.strip()]
    if dirty:
        info["generator"]["uncommitted"] = dirty        # the commits above are not the whole code this was built with
    (root / "BMK_PACKAGE.json").write_text(json.dumps(info, indent=1, ensure_ascii=False))
    (root / "README.md").write_text(readme(info, entries))
    files = sorted(f for f in root.rglob("*") if f.is_file() and f.name != "SHA256SUMS")
    (root / "SHA256SUMS").write_text("".join(f"{_sha(f)}  {f.relative_to(root)}\n" for f in files))
    tgz = root.parent / f"eval_package_{name}.tar.gz"
    with tarfile.open(tgz, "w:gz") as t:
        t.add(root, arcname=root.name)
    info.update(dir=str(root), tarball=str(tgz))
    log(f"[r1pro export] {name}: {len(entries)} layouts {info['layouts']}, {len(clo.inside)} files, "
        f"{len(clo.outside)} base assets required -> {tgz} ({tgz.stat().st_size / 1e6:.1f} MB)")
    return info


def readme(info: dict, entries: list) -> str:
    rows = "\n".join(f"| {e['layout']} | {e['task']} | {e['ref']['duration_s']} | {e['ref']['successes']}/{e['ref']['tries']} |"
                     for e in entries)
    nulls = "、".join(f"{k}：{'判失败' if v['ok'] else '未判失败'}（{v.get('end_reason')}）" for k, v in info["null_policies"].items())
    wuji = info["end_effector"] != "gripper"
    ee_zh = "Wuji 灵巧手" if wuji else "自带平行夹爪"
    robot = ("星海图 Galaxea R1 Pro（全向底盘，虚拟关节）+ " + (
        "Wuji Hand 2.2 右手（20 自由度），模型 `robot/galaxea_r1pro/r1pro_wuji.usda`（OmniGibson 资产 MIT + wuji-description MIT；增益取自 OmniGibson / wuji-sim）。"
        if wuji else f"自带{'左右两个' if info['hand_cfg'].endswith('_both.json') else '右手'}平行夹爪，模型 `robot/galaxea_r1pro/r1pro_gripper.usda`（OmniGibson 资产 MIT）。"))
    liquid = any((e["bindings"].get("geo") or {}).get("fluid") for e in entries if isinstance(e["bindings"].get("geo"), dict))
    both = info["hand_cfg"].endswith("_both.json")
    task = entries[0].get("instruction_zh") or entries[0]["instruction"]
    return f"""# {info['project']}（星海图 R1 Pro + {ee_zh}评测包）

- 机器人：{robot}
- 任务：{task}
- 模板：{info['template']}；layout：{', '.join(info['layouts'])}（参考解全部成功；该任务全部 layout 中参考解成功 {info['ref_success_all_layouts']}）。
- 空策略：{nulls}。判定卡 validate {info['card_validate']}，compile {info['card_compile']}；t_max {info['t_max_s']} s（参考解最长 {info['oracle_max_s']} s）。
- 生成代码：{info['generator']['commit']}；回放程序：evaluate_sim_bmk 分支 `r1pro-runner`（`repo/` 里有拷贝）。
{f"- **双手任务**：运行时必须用 `--hand-cfg {info['hand_cfg']}`。用单手配置的话判定器看不到左夹爪，所有策略都会判失败。" if both else ""}
{"- 有液体：运行器让机器人和所有物体在 CPU 物理上跑（开 CCD），只有液体在 GPU 上单独一个物理场景，240 Hz；这些由运行器自动设置，物理设置不对时拒绝开跑。`repo/` 里的判定文件要一起覆盖。" if liquid else ""}

| layout | 任务名 | 参考解用时 (s) | 参考解成功 / 次数 |
|---|---|---|---|
{rows}

## 安装
- `genie_sim_assets/` 下的文件拷到评测机的资产根目录（容器里是 `/geniesim_assets`）；场景底图、物体基础资产和机器人目录 `robot/galaxea_r1pro/`（`BMK_PACKAGE.json` 的 `requires`）评测机上要已有。
- `repo/` 拷到 evaluate_sim_bmk 仓库根目录下（`configs/bmkgen/...`、`tools/r1pro/run_episode.py`、`bmk/adapters/isaac_r1pro.py`、`bmk/adapters/geniesim_signals.py`、`{info['hand_cfg']}`，以及 `bmk/adapters/` 里的判定文件）。

## 运行
- 单个 layout（自己的策略服务在 `<host:port>`，接口 r1pro-bmk/0.1，见 run_episode.py 文件头）：
  `BMK_SPEC=<spec> BMK_CONTRACT=<contract> BMK_BINDINGS='<bindings json>' python3 tools/r1pro/run_episode.py --hand-cfg {info['hand_cfg']} --truth --task <task> --scene /geniesim_assets/<scene_usd> --policy <host:port> --max-s <t_max_steps / control_hz>`
- 参考解：generative-sim-bmk `tools/r1pro_episode.sh <manifest_r1pro.json> <task> <out_dir> <port> oracle <gpu>`，计划文件在 `ref/plans/`；录像在 `ref/videos/`（有的话）。
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("--task", default="")
    ap.add_argument("--max-layouts", type=int, default=5)
    ap.add_argument("--dest", default="")
    a = ap.parse_args()
    from bmkgen.pipeline import Ctx, Project
    out = Ctx(Project.load(a.project), llm_enabled=False).out
    rep = json.loads((out / "artifacts" / "r1_accept" / "report.json").read_text())
    for tid in ([a.task] if a.task else sorted(rep)):
        try:
            build(a.project, tid, a.max_layouts, a.dest)
        except RuntimeError as e:
            print(f"[r1pro export] {e}")


if __name__ == "__main__":
    main()
