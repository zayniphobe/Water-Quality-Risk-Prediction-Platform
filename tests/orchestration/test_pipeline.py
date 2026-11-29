from pipelines.kubeflow.pipeline import training


def test_compiled_graph_has_a_gate(tmp_path):
    import yaml
    from kfp import compiler

    output = tmp_path / "pipeline.yaml"
    compiler.Compiler().compile(training, str(output))
    tasks = yaml.safe_load(output.read_text())["root"]["dag"]["tasks"]
    assert {"prepare", "train", "evaluate"} <= set(tasks)
    assert "evaluate" in tasks["condition-branches-1"]["dependentTasks"]
    assert tasks["train"]["dependentTasks"] == ["prepare"]
