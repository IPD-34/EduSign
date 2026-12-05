"""Offline CPU compatibility check: tiny mT5, actual q/v LoRA, fp32 backward."""
import pytest


def test_mt5_qv_lora_forward_backward():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    peft = pytest.importorskip("peft")
    config = transformers.MT5Config(vocab_size=32, d_model=16, d_kv=8,
                                    d_ff=32, num_layers=1, num_decoder_layers=1,
                                    num_heads=2, dropout_rate=0.0)
    model = peft.get_peft_model(transformers.MT5ForConditionalGeneration(config),
                               peft.LoraConfig(task_type=peft.TaskType.SEQ_2_SEQ_LM,
                                               target_modules=["q", "v"], r=16,
                                               lora_alpha=32, lora_dropout=0.05))
    trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    assert trainable and all("lora_" in name and p.dtype == torch.float32 for name, p in trainable)
    assert all(".q." in name or ".v." in name for name, _ in trainable)
    loss = model(input_ids=torch.tensor([[2, 3, 1]]), labels=torch.tensor([[4, 1]])).loss
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for _, p in trainable)
