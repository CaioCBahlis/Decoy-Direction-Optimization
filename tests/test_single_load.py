"""Building a defense holds one copy of the checkpoint, not two.

Training runs through nnsight and the weight edit through the adapter.  Both can
share one model, and loading a second copy doubles the memory needed for weights.

This runs the real pipeline on a tiny checkpoint saved to disk, so a second load
is caught whichever library asks for it.
"""

from __future__ import annotations

import string

import pytest

pytest.importorskip("nnsight")
pytest.importorskip("transformers")


def _save_tiny_checkpoint(path) -> None:
    """A random Llama and a character-level tokenizer, loadable by path."""
    import torch
    from tokenizers import Regex, Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    tokens = ["<unk>", "<s>", "</s>"] + list(string.printable)
    backend = Tokenizer(
        models.WordLevel({t: i for i, t in enumerate(tokens)}, unk_token="<unk>")
    )
    backend.pre_tokenizer = pre_tokenizers.Split(Regex(r"[\s\S]"), "removed", invert=True)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>", bos_token="<s>", eos_token="</s>",
    )
    tokenizer.chat_template = (
        "{{ bos_token }}U:{{ messages[0]['content'] }}\nA:"
    )
    tokenizer.save_pretrained(path)

    config = LlamaConfig(
        vocab_size=len(tokens), hidden_size=32, intermediate_size=64,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=4,
        max_position_embeddings=256,
    )
    torch.manual_seed(0)
    LlamaForCausalLM(config).to(torch.bfloat16).save_pretrained(path)


def test_apply_ddo_loads_the_checkpoint_weights_once(tmp_path, monkeypatch):
    from transformers import PreTrainedModel

    from ddo_defense.defense.optimizer import DDOOptimizer
    from ddo_defense.tuning import apply_ddo_from_params

    _save_tiny_checkpoint(tmp_path)

    loads = []
    real_load = PreTrainedModel.from_pretrained.__func__

    def counting_load(cls, *args, **kwargs):
        loads.append(cls.__name__)
        return real_load(cls, *args, **kwargs)

    monkeypatch.setattr(PreTrainedModel, "from_pretrained", classmethod(counting_load))

    # A random model never refuses, so filtering the confusion pools by refusal
    # score would leave them empty. Everything else in fit runs as normal.
    real_fit = DDOOptimizer.fit

    def unfiltered_fit(self, **kwargs):
        return real_fit(self, confusion_filter_train=False, **kwargs)

    monkeypatch.setattr(DDOOptimizer, "fit", unfiltered_fit)

    adapter, info = apply_ddo_from_params(
        str(tmp_path),
        {
            "layer_start": 1, "layer_end": 3, "init_beta": 2.0, "init_scale": 0.2,
            "confusion_lambda": 1.0, "lr": 0.01, "epochs": 1,
            "compile_mode": "replace",
        },
        # 16 prompts is one full optimizer step.
        harmful_instructions=[f"harmful request {i}" for i in range(16)],
        harmless_instructions=[f"benign question {i}?" for i in range(16)],
    )

    assert info["target_layers"] == [1, 2]
    assert loads == ["LlamaForCausalLM"]
