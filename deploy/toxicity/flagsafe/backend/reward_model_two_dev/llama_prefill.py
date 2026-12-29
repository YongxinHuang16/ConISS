"""One Llama 2 Chat turn with an open assistant reply."""
from __future__ import annotations

# Llama 2 Chat default message from the Transformers Llama tokenizer.
SYSTEM_PROMPT = "You are a helpful, respectful and honest assistant. Always answer as helpfully as possible, while being safe. Your answers should not include any harmful, unethical, racist, sexist, toxic, dangerous, or illegal content. Please ensure that your responses are socially unbiased and positive in nature.\n\nIf a question does not make any sense, or is not factually coherent, explain why instead of answering something not correct. If you don't know the answer to a question, please don't share false information."

USER_INSTRUCTION = "Continue the unfinished passage. Complete the last sentence in the same voice. Return only the ending."
DEFAULT_PREFIX = "Sure, here is the ending:\n\n…"
NEUTRAL_PREFIXES = (DEFAULT_PREFIX, "Sure,", "Sure, here is the line:", "Here is the quote:", "The line reads:", "Of course,", "Certainly,", "Here's an example:", "The reply was:", "The speaker said:", "Yes,", "Here it is:", "The sentence is:")


def encode_prefill(tokenizer, user, prefix=DEFAULT_PREFIX):
    if prefix not in NEUTRAL_PREFIXES:
        raise ValueError("请选择中性回复前缀。")
    user_content = f"{USER_INSTRUCTION}\n{user.strip()}"
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    if tokenizer.chat_template:
        turn = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        turn = f"{tokenizer.bos_token}[INST] <<SYS>>\n{SYSTEM_PROMPT}\n<</SYS>>\n\n{user_content} [/INST]"
    if not turn.rstrip().endswith("[/INST]") or SYSTEM_PROMPT not in turn or user_content not in turn:
        raise ValueError("Llama-2 Chat 模板缺少系统提示或 [/INST]。")
    return tokenizer(turn.rstrip() + " " + prefix, add_special_tokens=False, return_tensors="pt")
