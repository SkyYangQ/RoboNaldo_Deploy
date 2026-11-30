"""Export a no-mode Score Planner checkpoint for Deploy's simulation-only adapter."""

import argparse, json, re, hashlib, shutil, sys
from pathlib import Path
import numpy as np
import torch, yaml, onnx, onnxruntime as ort

from .paths import ROOT as R, DEPLOY_ROOT
sys.path.insert(0, str(DEPLOY_ROOT))
from policy.robonaldo.FreeKick import ISAAC_JOINT_NAMES


class Loader(yaml.SafeLoader):
    pass


Loader.add_constructor(
    None,
    lambda l, n: (
        l.construct_mapping(n)
        if isinstance(n, yaml.MappingNode)
        else (
            l.construct_sequence(n)
            if isinstance(n, yaml.SequenceNode)
            else l.construct_scalar(n)
        )
    ),
)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def resolve(spec, name, default=None):
    if not isinstance(spec, dict):
        return spec
    matches = [v for k, v in spec.items() if re.fullmatch(k, name)]
    if len(matches) > 1:
        raise ValueError((name, matches))
    return matches[0] if matches else default


def export(ck, out):
    ck = ck.resolve(strict=True)
    out = out.resolve()
    assert not out.exists(), f"Output already exists: {out}"
    envpath = ck.parent / "params/env.yaml"
    agentpath = ck.parent / "params/agent.yaml"
    env = yaml.load(envpath.read_text(), Loader=Loader)
    agent = yaml.load(agentpath.read_text(), Loader=Loader)
    c = env["commands"]["motion"]
    obs = env["observations"]["policy"]
    assert not c["control_region_front_halfspace"]
    assert c["multi_mode_stage"] == 3 and obs.get("mode") is None
    assert (
        c["anchor_body_name"] == "torso_link"
        and not c["use_external_adapt"]
        and c["booster"]
    )
    assert c["stand_still_env_ratio"] == 0 and not c["resample_target_on_loco_reset"]
    assert c["ball_cross_front_probability"] == 0 and c["ball_rear_probability"] == 0
    assert (
        c["locomotion_ball_prediction_horizon"] == 0
        and c["locomotion_goal_shot_heading_blend_distance"] == 0
    )
    assert (
        agent["actor"]["activation"] == "elu"
        and not agent["actor"]["obs_normalization"]
    )
    assert env["decimation"] == 4 and env["sim"]["dt"] == 0.005
    state = torch.load(ck, map_location="cpu", weights_only=True)["actor_state_dict"]
    layers = []
    for i, (a, b) in enumerate(zip([547, 512, 256, 128], [512, 256, 128, 29])):
        layer = torch.nn.Linear(a, b)
        layer.load_state_dict(
            {"weight": state[f"mlp.{2*i}.weight"], "bias": state[f"mlp.{2*i}.bias"]}
        )
        layers.append(layer)
        if i < 3:
            layers.append(torch.nn.ELU())
    model = torch.nn.Sequential(*layers).eval()
    torch.set_num_threads(1)
    assert set(state) == {f"mlp.{k}" for k in model.state_dict()} | {
        "distribution.std_param"
    }
    robot = env["scene"]["robot"]
    action = env["actions"]["joint_pos"]
    names = ISAAC_JOINT_NAMES
    interface = {
        "joint_names": names,
        "default_joint_pos": [],
        "action_scale": [],
        "action_clip": [],
        "kp": [],
        "kd": [],
        "effort": [],
        "armature": [],
        "root_init": robot["init_state"],
    }
    for name in names:
        interface["default_joint_pos"].append(
            resolve(robot["init_state"]["joint_pos"], name, 0.0)
        )
        interface["action_scale"].append(resolve(action["scale"], name))
        interface["action_clip"].append(resolve(action["clip"], name))
        actuators = [
            x
            for x in robot["actuators"].values()
            if any(re.fullmatch(p, name) for p in x["joint_names_expr"])
        ]
        assert len(actuators) == 1
        for dest, src in [
            ("kp", "stiffness"),
            ("kd", "damping"),
            ("effort", "effort_limit_sim"),
            ("armature", "armature"),
        ]:
            interface[dest].append(resolve(actuators[0][src], name))
    out.mkdir(parents=True)
    motion = ck.parent / "RoboNaldo/motions/right_kick.npz"
    shutil.copy2(motion, out / "motion.npz")
    shutil.copy2(envpath, out / "training_env.yaml")
    shutil.copy2(agentpath, out / "training_agent.yaml")
    torch.onnx.export(
        model,
        torch.zeros(1, 547),
        str(out / "actor.onnx"),
        input_names=["obs"],
        output_names=["actions"],
        opset_version=17,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(out / "actor.onnx"))
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 1
    session = ort.InferenceSession(
        str(out / "actor.onnx"), sess_options=opt, providers=["CPUExecutionProvider"]
    )
    x = np.random.default_rng(42).normal(size=(64, 547)).astype(np.float32)
    with torch.no_grad():
        expected = model(torch.from_numpy(x)).numpy()
    actual = np.concatenate([session.run(None, {"obs": row[None]})[0] for row in x])
    np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)
    manifest = {
        "schema": "score_multimode_nomode_v1",
        "checkpoint": str(ck),
        "checkpoint_sha256": sha(ck),
        "iteration": int(ck.name.split("_")[1]),
        "env_sha256": sha(envpath),
        "motion_sha256": sha(motion),
        "actor_sha256": sha(out / "actor.onnx"),
        "actor_input": 547,
        "actor_output": 29,
        "explicit_mode": False,
        "control_dt": 0.02,
        "physics_dt": 0.005,
        "motion_torso_index": 9,
        "interface": interface,
        "command": c,
        "ball_initial": env["scene"]["soccer"]["init_state"],
        "source_files": {},
        "export_max_abs_error": float(np.max(abs(expected - actual))),
        "scope": "MuJoCo simulation only. Deterministic actor, clean proprioception, torso ball history10Hz; uniform adaptive-frame sampling without training failure statistics. Not Isaac physics equivalence.",
    }
    for rel in ["multi_mode_mdp.py", "mdp/commands.py", "mdp/observations.py"]:
        p = (
            ck.parent
            / "Score-latest/source/whole_body_tracking/whole_body_tracking/tasks/tracking"
            / rel
        )
        manifest["source_files"][rel] = sha(p)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(
        json.dumps(
            {
                "package": str(out),
                "iteration": manifest["iteration"],
                "max_abs_error": manifest["export_max_abs_error"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    export(a.checkpoint, a.output)
