"""Turn a Whisper model saved in the Hugging Face layout into the layout of the openai-whisper package."""
import sys, torch
from transformers import WhisperForConditionalGeneration

MAP = [
    ("layers", "blocks"), ("fc1", "mlp.0"), ("fc2", "mlp.2"), ("final_layer_norm", "mlp_ln"),
    (".self_attn.q_proj", ".attn.query"), (".self_attn.k_proj", ".attn.key"), (".self_attn.v_proj", ".attn.value"),
    (".self_attn_layer_norm", ".attn_ln"), (".self_attn.out_proj", ".attn.out"),
    (".encoder_attn.q_proj", ".cross_attn.query"), (".encoder_attn.k_proj", ".cross_attn.key"),
    (".encoder_attn.v_proj", ".cross_attn.value"), (".encoder_attn_layer_norm", ".cross_attn_ln"),
    (".encoder_attn.out_proj", ".cross_attn.out"), ("decoder.layer_norm.", "decoder.ln."),
    ("encoder.layer_norm.", "encoder.ln_post."), ("embed_tokens", "token_embedding"),
    ("encoder.embed_positions.weight", "encoder.positional_embedding"),
    ("decoder.embed_positions.weight", "decoder.positional_embedding"), ("layer_norm", "ln_post"),
]
src, dst = sys.argv[1], sys.argv[2]
m = WhisperForConditionalGeneration.from_pretrained(src)
c = m.config
sd = {}
for k, v in m.model.state_dict().items():
    for a, b in MAP:
        k = k.replace(a, b)
    sd[k] = v
dims = dict(n_mels=c.num_mel_bins, n_vocab=c.vocab_size, n_audio_ctx=c.max_source_positions, n_audio_state=c.d_model,
            n_audio_head=c.encoder_attention_heads, n_audio_layer=c.encoder_layers, n_text_ctx=c.max_target_positions,
            n_text_state=c.d_model, n_text_head=c.decoder_attention_heads, n_text_layer=c.decoder_layers)
torch.save({"dims": dims, "model_state_dict": sd}, dst)
import whisper
w = whisper.load_model(dst, device="cpu")
print("ok", dims, w.is_multilingual)
