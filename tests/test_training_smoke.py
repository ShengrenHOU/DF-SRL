import importlib.util
from pathlib import Path


def _load_df_srl_module():
    script_path = Path(__file__).resolve().parents[1] / "DF-SRL.py"
    spec = importlib.util.spec_from_file_location("df_srl_main", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_training_smoke_cpu(tmp_path):
    mod = _load_df_srl_module()
    args = mod.Arguments()
    args.cwd = str(tmp_path / "run")
    args.num_episode = 2
    args.target_step = 8
    args.warmup_steps = 8
    args.batch_size = 4
    args.repeat_times = 1
    args.net_dim = 32
    args.gpu_id = -1
    args.visible_gpu = ""
    args.safety_solver = "scipy"
    args.save_network = False
    args.use_wandb = False
    args.random_seed_list = [42]

    losses = mod.run_training(args)
    assert len(losses["critic_loss"]) == 2
    assert len(losses["actor_loss"]) == 2
