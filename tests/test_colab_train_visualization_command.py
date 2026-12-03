import ast
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace


REPO_ROOT = Path(__file__).resolve().parents[1]
COLAB_TRAIN = REPO_ROOT / "scripts" / "colab_train.py"


def evaluate_visualization_command() -> list[str]:
    tree = ast.parse(COLAB_TRAIN.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        if not any(isinstance(target, ast.Name) and target.id == "viz_cmd" for target in node.targets):
            continue

        expression = ast.Expression(body=node.value)
        ast.fix_missing_locations(expression)
        namespace = {
            "sys": SimpleNamespace(executable="/usr/bin/python3"),
            "str": str,
            "model_path": Path("/tmp/model_final.pth"),
            "data_root": Path("/tmp/wildtrack"),
            "viz_dir": "/tmp/visualization",
            "args": SimpleNamespace(
                fusion_mode="geo_confidence_v1",
                backbone="mobilenet_v2",
            ),
        }
        return eval(compile(expression, str(COLAB_TRAIN), "eval"), namespace)

    raise AssertionError("viz_cmd assignment not found")


class ColabTrainVisualizationCommandTest(unittest.TestCase):
    def test_forwards_checkpoint_model_topology(self) -> None:
        command = evaluate_visualization_command()

        self.assertIn("--fusion_mode", command)
        self.assertEqual(command[command.index("--fusion_mode") + 1], "geo_confidence_v1")
        self.assertIn("--backbone", command)
        self.assertEqual(command[command.index("--backbone") + 1], "mobilenet_v2")


if __name__ == "__main__":
    unittest.main()
