import ast
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace


REPO_ROOT = Path(__file__).resolve().parents[1]
COLAB_TRAIN = REPO_ROOT / "scripts" / "colab_train.py"


def evaluate_command(assignment_name: str) -> list[str]:
    tree = ast.parse(COLAB_TRAIN.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        if not any(
            isinstance(target, ast.Name) and target.id == assignment_name
            for target in node.targets
        ):
            continue

        expression = ast.Expression(body=node.value)
        ast.fix_missing_locations(expression)
        namespace = {
            "sys": SimpleNamespace(executable="/usr/bin/python3"),
            "str": str,
            "model_path": Path("/tmp/model_final.pth"),
            "data_root": Path("/tmp/wildtrack"),
            "val_out": Path("/tmp/val_results.json"),
            "eval_out": Path("/tmp/eval_results.json"),
            "viz_dir": "/tmp/visualization",
            "best_thr": "0.325",
            "best_nms": "6.0",
            "args": SimpleNamespace(
                epochs=10,
                max_frames=320,
                seed=42,
                bev_pos_weight=1.0,
                device="cuda",
                loss_type="mse",
                offset_weight=0.0,
                fusion_mode="geo_confidence_v1",
                backbone="mobilenet_v2",
                bev_head_mode="dilated",
            ),
        }
        return eval(compile(expression, str(COLAB_TRAIN), "eval"), namespace)

    raise AssertionError(f"{assignment_name} assignment not found")


def evaluate_visualization_command() -> list[str]:
    return evaluate_command("viz_cmd")


class ColabTrainVisualizationCommandTest(unittest.TestCase):
    def test_forwards_checkpoint_model_topology(self) -> None:
        command = evaluate_visualization_command()

        self.assertIn("--fusion_mode", command)
        self.assertEqual(command[command.index("--fusion_mode") + 1], "geo_confidence_v1")
        self.assertIn("--backbone", command)
        self.assertEqual(command[command.index("--backbone") + 1], "mobilenet_v2")

    def test_forwards_bev_head_to_all_checkpoint_commands(self) -> None:
        for assignment_name in ("train_cmd", "val_cmd", "eval_cmd", "viz_cmd"):
            with self.subTest(assignment_name=assignment_name):
                command = evaluate_command(assignment_name)
                self.assertIn("--bev_head_mode", command)
                self.assertEqual(
                    command[command.index("--bev_head_mode") + 1],
                    "dilated",
                )


if __name__ == "__main__":
    unittest.main()
