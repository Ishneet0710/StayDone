"""Rho policy server for RoboEval glue. Uses Rho's own SimEvalConfig/PolicyInterface (same preprocessing as rho.eval) and
their websocket server, with a trivial adapter: the client sends the policy-format obs (made by Rho's RoboevalWrapper._process_input),
the server returns the action chunk (chunk_size, 20) in the policy action space (absolute ee 6d), before Rho's _process_output.
Per-request noise seed: client sends 'noise_seed'; server does torch.manual_seed(noise_seed) right before sampling (blocking, so deterministic).
usage: PYTHONPATH=rhobotics/environments/roboeval python rho_server.py --config_path=.../eval_ee_6d_pos.yaml --pretrained_checkpoint=... --port=8800 [--policy.attention_implementation=sdpa]
"""
import os, sys, logging
import numpy as np, torch, draccus
from env import RoboevalEnvConfig  # noqa  (registers env config, as environments/roboeval/eval.py does)
from rho.eval.eval import _make_policy_interface_config, _initialize_default_checkpoint
from rho.eval.eval_config import SimEvalConfig
from rho.eval.policy_interface import PolicyInterface
from rho.policies import make_policy
from rho.checkpoints import checkpoint_read_lease
from rho.server.open_pi_server import WebsocketPolicyServer
from rho.utils import init_logging


class Adapter:
    policy_action_type = "ee_6d_pos"
    def __init__(self, device): self.device = device
    def process_input(self, inp):
        obs = {}
        for k, v in inp.items():
            if k in ("noise_seed", "task"): continue
            if isinstance(v, np.ndarray) and v.dtype != np.bool_: obs[k] = torch.from_numpy(v.copy()).to(self.device)
            else: obs[k] = v
        obs["task"] = [inp["task"]] if isinstance(inp["task"], str) else list(inp["task"])
        ns = inp.get("noise_seed")
        if ns is not None:
            torch.manual_seed(int(ns)); torch.cuda.manual_seed_all(int(ns))
        return obs
    def process_output(self, actions):
        return actions.float().cpu().numpy()[0]


@draccus.wrap()
def main(cfg: SimEvalConfig):
    init_logging(console_level=cfg.log_level)
    _initialize_default_checkpoint(cfg)
    port = int(os.environ.get("RHO_PORT", "8800"))
    if os.environ.get("RHO_ATTENTION"):  # e.g. sdpa where flash_attn is not installed; the checkpoint's config overrides the command line
        cfg.policy.attention_implementation = os.environ["RHO_ATTENTION"]
    with checkpoint_read_lease(cfg.pretrained_checkpoint):
        policy = make_policy(cfg.policy)
        policy.load_from_pretrained(cfg.pretrained_checkpoint)
        policy.eval()
        if hasattr(policy, "model"):
            for m in policy.model.modules():
                if hasattr(m, "enable_gradient_checkpointing"): m.enable_gradient_checkpointing = False
        pi = PolicyInterface(_make_policy_interface_config(cfg, policy))
        print("READY chunk", pi.horizon, "exec_horizon", pi.execution_horizon, "device", pi.device, flush=True)
        WebsocketPolicyServer(pi, Adapter(pi.device), "127.0.0.1", port).serve_forever()

if __name__ == "__main__":
    main()
