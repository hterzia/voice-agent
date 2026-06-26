# training/__init__.py
# Lazy re-exports: modules moved to subdirs are still importable at their old paths.
# e.g. `from training.self_play import SelfPlayRunner` works even though
# self_play.py is now at training/eval/self_play.py.
#
# Also supports `python -m training.self_play` by delegating to the real module's
# file-based loader, so runpy can find and execute it.

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import sys
import types

_MOVED = {
    # eval/
    "training.eval_phone": "training.eval.eval_phone",
    "training.evaluate": "training.eval.evaluate",
    "training.run_benchmarks": "training.eval.run_benchmarks",
    "training.score": "training.eval.score",
    "training.self_play": "training.eval.self_play",
    "training.serve_benchmark": "training.eval.serve_benchmark",
    "training.validate_training_path": "training.eval.validate_training_path",
    "training.vastai_benchmark": "training.eval.vastai_benchmark",
    # data_pipeline/
    "training.annotate_real_calls": "training.data_pipeline.annotate_real_calls",
    "training.build_dual_role_dataset": "training.data_pipeline.build_dual_role_dataset",
    "training.convert_all_datasets": "training.data_pipeline.convert_all_datasets",
    "training.create_subset": "training.data_pipeline.create_subset",
    "training.curate_dataset": "training.data_pipeline.curate_dataset",
    "training.download_datasets": "training.data_pipeline.download_datasets",
    "training.extract_goals": "training.data_pipeline.extract_goals",
    "training.generate_outbound_data": "training.data_pipeline.generate_outbound_data",
    "training.prepare_data": "training.data_pipeline.prepare_data",
    "training.prepare_sft_dpo": "training.data_pipeline.prepare_sft_dpo",
    "training.preprocess": "training.data_pipeline.preprocess",
    # trainers/
    "training.finetune": "training.trainers.finetune",
    "training.train": "training.trainers.train",
    "training.train_4b_8b": "training.trainers.train_4b_8b",
    "training.train_full": "training.trainers.train_full",
    "training.train_unsloth": "training.trainers.train_unsloth",
    # tts/
    "training.dataset": "training.tts.dataset",
    "training.infer": "training.tts.infer",
    "training.lora_utils": "training.tts.lora_utils",
    "training.record": "training.tts.record",
    "training.record_web": "training.tts.record_web",
}


class _MovedModuleFinder(importlib.abc.MetaPathFinder):
    """Redirect imports of moved training submodules to their new locations."""

    def find_spec(self, fullname, path, _target=None):
        if fullname not in _MOVED:
            return None
        real_name = _MOVED[fullname]
        # Temporarily remove ourselves to avoid recursion
        sys.meta_path.remove(self)
        try:
            real_spec = importlib.util.find_spec(real_name)
        finally:
            sys.meta_path.insert(0, self)
        if real_spec is None:
            return None
        # Build a new spec for the alias name using the real file's source loader.
        # This gives runpy a proper get_code() and gives import a proper exec_module().
        return importlib.util.spec_from_file_location(
            fullname,
            real_spec.origin,
            submodule_search_locations=real_spec.submodule_search_locations,
        )


# Install the finder once
if not any(isinstance(f, _MovedModuleFinder) for f in sys.meta_path):
    sys.meta_path.insert(0, _MovedModuleFinder())
