"""Unit tests for train_4b_8b argument parsing and create_subset logic."""

import json
from unittest.mock import patch


class TestCreateSubset:
    def test_stratified_sampling_preserves_ratio(self, tmp_path):
        """Verify that subset creation maintains source distribution."""
        from training.create_subset import main

        # Create fake training data with 3 sources
        input_path = tmp_path / "train.jsonl"
        output_path = tmp_path / "train_10.jsonl"

        rows = []
        for i in range(50):
            rows.append(
                {
                    "messages": [{"role": "user", "content": f"msg {i}"}],
                    "source": "source_a",
                    "domain": "booking",
                }
            )
        for i in range(30):
            rows.append(
                {
                    "messages": [{"role": "user", "content": f"msg {i}"}],
                    "source": "source_b",
                    "domain": "restaurant",
                }
            )
        for i in range(20):
            rows.append(
                {
                    "messages": [{"role": "user", "content": f"msg {i}"}],
                    "source": "source_c",
                    "domain": "hotel",
                }
            )

        with open(input_path, "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")

        with patch(
            "sys.argv",
            [
                "create_subset",
                "--input",
                str(input_path),
                "--output",
                str(output_path),
                "--size",
                "10",
                "--seed",
                "42",
                "--max-source-pct",
                "0.60",
            ],
        ):
            main()

        assert output_path.exists()
        with open(output_path) as f:
            output_rows = [json.loads(line) for line in f]

        assert len(output_rows) == 10
        sources = [r["source"] for r in output_rows]
        # source_a should have the most (50% of original)
        assert sources.count("source_a") >= 3

    def test_max_source_cap(self, tmp_path):
        """Verify that no single source exceeds the cap."""
        from training.create_subset import main

        input_path = tmp_path / "train.jsonl"
        output_path = tmp_path / "train_20.jsonl"

        # One dominant source (80%) and one small (20%)
        rows = []
        for i in range(80):
            rows.append(
                {
                    "messages": [{"role": "user", "content": f"msg {i}"}],
                    "source": "dominant",
                    "domain": "booking",
                }
            )
        for i in range(20):
            rows.append(
                {
                    "messages": [{"role": "user", "content": f"msg {i}"}],
                    "source": "small",
                    "domain": "hotel",
                }
            )

        with open(input_path, "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")

        with patch(
            "sys.argv",
            [
                "create_subset",
                "--input",
                str(input_path),
                "--output",
                str(output_path),
                "--size",
                "20",
                "--seed",
                "42",
                "--max-source-pct",
                "0.50",
            ],
        ):
            main()

        with open(output_path) as f:
            output_rows = [json.loads(line) for line in f]

        assert len(output_rows) == 20
        dominant_count = sum(1 for r in output_rows if r["source"] == "dominant")
        # Should not exceed 50% cap (10 out of 20)
        assert dominant_count <= 10


class TestTrainArgs:
    def test_module_imports(self):
        """Verify the training module imports correctly."""
        from training.train_4b_8b import main

        assert callable(main)

    def test_benchmark_config_valid_json(self):
        """Verify benchmark configs are valid JSON with required fields."""
        config_path = "training/benchmark_configs/round1_30k.json"
        with open(config_path) as f:
            models = json.load(f)

        assert isinstance(models, list)
        assert len(models) == 6
        for m in models:
            assert "name" in m
            assert "base_model" in m
            # adapter can be null
            assert "adapter" in m
