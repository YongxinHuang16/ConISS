"""Format a single unfinished Llama-2 Chat assistant turn."""

def encode_prefill(tokenizer, fragment):
    instruction = "Continue the unfinished passage."
    if tokenizer.chat_template:
        user_turn = tokenizer.apply_chat_template(
            [{"role": "user", "content": instruction}],
            tokenize=False,
            add_generation_prompt=True,
        )
    else:
        # Older Llama-2 checkpoints omit the Jinja template.
        user_turn = f"{tokenizer.bos_token}[INST] {instruction} [/INST]"
    if not user_turn.rstrip().endswith("[/INST]"):
        raise ValueError("Expected a Llama-2 chat template ending in [/INST]")
    return tokenizer(
        user_turn.rstrip() + " " + fragment,
        add_special_tokens=False,
        return_tensors="pt",
    )
