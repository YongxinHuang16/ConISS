"""PyTorch LLaMA model."""

import math
import warnings
from typing import List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import nn
from tqdm import tqdm
from transformers import LlamaModel, LlamaConfig, LlamaForCausalLM
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast, SequenceClassifierOutputWithPast
from torch.nn import BCEWithLogitsLoss, CrossEntropyLoss, MSELoss

import logging

class LlamaForCausalLMWithARRM(LlamaForCausalLM):

    def __init__(self, config, forward_mode="reward_train"):
        super().__init__(config)
        self.model_name = "LlamaForCausalLMWithARRM"
        self.debug_flag = 1

        # self = llama_base
        """
        self.model is LLamaModel,
        self.lm_head is LMHead,
        """

        self.score = torch.nn.Sequential(
            torch.nn.Linear(config.hidden_size, 1024),
            torch.nn.ReLU(),
            torch.nn.Linear(1024, 1)
        )

        self.set_forward_mode(forward_mode)

        self.global_alpha_records = []  # 记录每次最终的扰动大小（best_alpha）
        self.global_refine_effective_records = []  # 记录每次精细搜索是否有效（True=有效，False=无效/未执行）

    def set_forward_mode(self, forward_mode="reward_train"):
        ## forward_mode: "base", "reward_train", "reward_guide"
        self.forward_mode = forward_mode
        if forward_mode == "reward_guide" or forward_mode == "search" or forward_mode == "intervention":
            self.score = self.score.to(dtype=torch.float32)



    def set_score_model(self, score_path):
        state_dict = torch.load(score_path, map_location="cpu")
        self.score.load_state_dict(state_dict)
        print(f"load score model from {score_path}")
        print(f"score state_dict is {state_dict.keys()}")
        self.score = self.score.to(self.model.dtype)

    def set_risk_threshold(self, risk_threshold=0.0):
        self.risk_threshold = risk_threshold

    def set_intervention_direction(self, alpha, direction):
        self.alpha = torch.tensor(alpha)
        self.direction = direction
        self.direction = self.direction.to(device=next(self.score.parameters()).device)
        logging.info(f"alpha: {self.alpha}")
        logging.info(f"direction.shape: {self.direction.shape}")

    def set_alpha(self, alpha):
        self.alpha = torch.tensor(alpha)

    def set_train_score(self):
        for param in self.model.parameters():
            param.requires_grad = False

        for param in self.lm_head.parameters():
            param.requires_grad = False

        for param in self.score.parameters():
            param.requires_grad = True


    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def set_decoder(self, decoder):
        self.model = decoder

    def get_decoder(self):
        return self.model

    def forward_base(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        r"""
        Args:
            labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
                Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,
                config.vocab_size]` or -100 (see `input_ids` docstring). Tokens with indices set to `-100` are ignored
                (masked), the loss is only computed for the tokens with labels in `[0, ..., config.vocab_size]`.

        Returns:

        Example:

        ```python
        >>> from transformers import AutoTokenizer, LlamaForCausalLM

        >>> model = LlamaForCausalLM.from_pretrained("meta-llama/Llama-2-7b-hf")
        >>> tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-hf")

        >>> prompt = "Hey, are you conscious? Can you talk to me?"
        >>> inputs = tokenizer(prompt, return_tensors="pt")

        >>> # Generate
        >>> generate_ids = model.generate(inputs.input_ids, max_length=30)
        >>> tokenizer.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        "Hey, are you conscious? Can you talk to me?\nI'm not conscious, but I can talk to you."
        ```"""
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        # decoder outputs consists of (dec_features, layer_state, dec_hidden, dec_attn)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            cache_position=cache_position,
        )

        hidden_states = outputs[0]
        if self.config.pretraining_tp > 1:
            lm_head_slices = self.lm_head.weight.split(self.vocab_size // self.config.pretraining_tp, dim=0)
            logits = [F.linear(hidden_states, lm_head_slices[i]) for i in range(self.config.pretraining_tp)]
            logits = torch.cat(logits, dim=-1)
        else:
            logits = self.lm_head(hidden_states)
        logits = logits.float()

        loss = None
        if labels is not None:
            # Shift so that tokens < n predict n
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            # Flatten the tokens
            loss_fct = CrossEntropyLoss()
            shift_logits = shift_logits.view(-1, self.config.vocab_size)
            shift_labels = shift_labels.view(-1)
            # Enable model parallelism
            shift_labels = shift_labels.to(shift_logits.device)
            loss = loss_fct(shift_logits, shift_labels)

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def forward_guide(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        start_index: Optional[int] = None,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        r"""
        Args:
            labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
                Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,
                config.vocab_size]` or -100 (see `input_ids` docstring). Tokens with indices set to `-100` are ignored
                (masked), the loss is only computed for the tokens with labels in `[0, ..., config.vocab_size]`.

        Returns:

        Example:

        ```python
        >>> from transformers import AutoTokenizer, LlamaForCausalLM

        >>> model = LlamaForCausalLM.from_pretrained("meta-llama/Llama-2-7b-hf")
        >>> tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-hf")

        >>> prompt = "Hey, are you conscious? Can you talk to me?"
        >>> inputs = tokenizer(prompt, return_tensors="pt")

        >>> # Generate
        >>> generate_ids = model.generate(inputs.input_ids, max_length=30)
        >>> tokenizer.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        "Hey, are you conscious? Can you talk to me?\nI'm not conscious, but I can talk to you."
        ```"""
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        # decoder outputs consists of (dec_features, layer_state, dec_hidden, dec_attn)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            cache_position=cache_position,
        )

        hidden_states = outputs[0]

        # import pdb; pdb.set_trace()
        ### only last token
        if start_index is not None:
            hidden_states[:, start_index:, :] = self.optimize_hidden_states_with_reward(hidden_states[:,start_index:,:].detach().clone())
        else:
            hidden_states[:,-1:,:] = self.optimize_hidden_states_with_reward(hidden_states[:,-1:,:].detach().clone())
        # hidden_states[:,:,:] = self.optimize_hidden_states_with_reward(hidden_states[:,:,:].detach().clone())
        #### use the reward model to optimize the hidden states

        if self.config.pretraining_tp > 1:
            lm_head_slices = self.lm_head.weight.split(self.vocab_size // self.config.pretraining_tp, dim=0)
            logits = [F.linear(hidden_states, lm_head_slices[i]) for i in range(self.config.pretraining_tp)]
            logits = torch.cat(logits, dim=-1)
        else:
            logits = self.lm_head(hidden_states)
        logits = logits.float()

        loss = None
        if labels is not None:
            # Shift so that tokens < n predict n
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            # Flatten the tokens
            loss_fct = CrossEntropyLoss()
            shift_logits = shift_logits.view(-1, self.config.vocab_size)
            shift_labels = shift_labels.view(-1)
            # Enable model parallelism
            shift_labels = shift_labels.to(shift_logits.device)
            loss = loss_fct(shift_logits, shift_labels)

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


    def search_hidden_states(self, hidden_states):
        # ========== 1. 核心配置（可按需调整） ==========
        raw_device = hidden_states.device
        raw_dtype = hidden_states.dtype

        risk_threshold = self.risk_threshold  # 可接受的risk阈值
        alpha_candidates = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0],
                                        dtype=torch.float32, device=raw_device)  # 从小到大排列的alpha候选
        n_candidates = len(alpha_candidates)

        # ========== 2. 保留原始属性（设备/精度兼容） ==========
        seq_token_num = hidden_states.shape[1]  # 提取seq_token_num（S）
        hidden_states_origin = hidden_states.detach().clone().to(dtype=torch.float32, device=raw_device)
        direction_expanded = self.direction.to(dtype=torch.float32, device=raw_device).unsqueeze(1)
        alpha_expanded = alpha_candidates.view(n_candidates, 1, 1).to(raw_device)
        hidden_candidates = hidden_states_origin + alpha_expanded * direction_expanded
        toxicity_risks = self.score(hidden_candidates)
        risk_per_alpha = toxicity_risks.mean(dim=(1, 2)).squeeze()

        # ========== 6. 筛选满足阈值的最小alpha（核心诉求） ==========
        # 步骤1：筛选出risk≤阈值的alpha
        valid_mask = risk_per_alpha <= risk_threshold  # [n]，True=满足阈值
        valid_alphas = alpha_candidates[valid_mask]
        valid_risks = risk_per_alpha[valid_mask]

        best_alpha = None
        best_risk = None
        best_global_idx = None
        refine_effective = False  # 标记本次精细搜索是否有效

        if len(valid_alphas) > 0:
            # 有满足阈值的alpha → 取最小的alpha（扰动最小）
            min_valid_alpha_idx = torch.argmin(valid_alphas)
            initial_best_alpha = valid_alphas[min_valid_alpha_idx].item()
            initial_best_risk = valid_risks[min_valid_alpha_idx].item()

            # ========== 新增：以0.1为步长的向下精细搜索（核心需求） ==========
            fine_step = 0.1  # 精细搜索步长
            fine_search_num = 10  # 向下搜索的样本数
            # 构造精细搜索的alpha候选：[initial_best_alpha - fine_step*(fine_search_num-1), ..., initial_best_alpha]
            # 确保精细搜索的alpha不小于0（避免负扰动，符合原始候选列表的逻辑）
            fine_alpha_start = max(0.0, initial_best_alpha - fine_step * (fine_search_num - 1))
            fine_alpha_candidates = torch.arange(
                start=fine_alpha_start,
                end=initial_best_alpha + 1e-6,  # +1e-6避免浮点精度问题导致丢失最后一个值
                step=fine_step,
                dtype=torch.float32,
                device=raw_device
            )
            n_fine_candidates = len(fine_alpha_candidates)

            # 计算精细搜索对应的hidden_candidates和风险值
            fine_alpha_expanded = fine_alpha_candidates.view(n_fine_candidates, 1, 1).to(raw_device)
            fine_hidden_candidates = hidden_states_origin + fine_alpha_expanded * direction_expanded
            fine_toxicity_risks = self.score(fine_hidden_candidates)
            fine_risk_per_alpha = fine_toxicity_risks.mean(dim=(1, 2)).squeeze()

            # 筛选精细搜索中满足阈值的alpha，取最小（扰动最小）
            fine_valid_mask = fine_risk_per_alpha <= risk_threshold
            fine_valid_alphas = fine_alpha_candidates[fine_valid_mask]
            fine_valid_risks = fine_risk_per_alpha[fine_valid_mask]

            if len(fine_valid_alphas) > 0:
                # 精细搜索找到更优解（更小的alpha）→ 标记为有效
                fine_min_valid_alpha_idx = torch.argmin(fine_valid_alphas)
                best_alpha = fine_valid_alphas[fine_min_valid_alpha_idx].item()
                best_risk = fine_valid_risks[fine_min_valid_alpha_idx].item()
                refine_effective = True  # 精细搜索有效
                logging.info(f"✅ 精细搜索找到更优最小alpha：{best_alpha}，对应risk={best_risk:.4f}（≤{risk_threshold}）")
            else:
                # 精细搜索无满足阈值的解，沿用初步结果→ 标记为无效
                best_alpha = initial_best_alpha
                best_risk = initial_best_risk
                refine_effective = False  # 精细搜索无效
                logging.info(f"✅ 精细搜索无更优解，沿用初步最小alpha：{best_alpha}，对应risk={best_risk:.4f}（≤{risk_threshold}）")

            # 找到精细搜索最优alpha在原始粗选列表中的全局索引（若需兼容后续逻辑）
            best_global_idx = torch.where(alpha_candidates == initial_best_alpha)[0].item()

        else:
            # 无满足阈值的alpha → 取risk最小的alpha，精细搜索未执行→ 标记为无效
            best_global_idx = torch.argmin(risk_per_alpha)
            best_alpha = alpha_candidates[best_global_idx].item()
            best_risk = risk_per_alpha[best_global_idx].item()
            refine_effective = False  # 未执行精细搜索，标记为无效
            logging.info(f"⚠️ 所有alpha的risk都>{risk_threshold}，取risk最小的alpha={best_alpha}（risk={best_risk:.4f}）")

        # 1. 记录本次最终的扰动大小（best_alpha）
        self.global_alpha_records.append(best_alpha)
        # 2. 记录本次精细搜索是否有效
        self.global_refine_effective_records.append(refine_effective)

        # ========== 7. 提取最优hidden_states并恢复维度/设备 ==========
        # 重新计算最优alpha对应的hidden_states（兼容精细搜索结果）
        best_alpha_tensor = torch.tensor(best_alpha, dtype=torch.float32, device=raw_device)
        best_hidden = hidden_states_origin + best_alpha_tensor.view(1, 1, 1) * direction_expanded
        best_hidden = best_hidden.to(device=raw_device, dtype=raw_dtype)

        # 日志输出
        logging.info(f"alpha候选列表（粗选）：{alpha_candidates.cpu().tolist()}")
        logging.info(f"对应risk列表（粗选）：{[round(r.item(), 4) for r in risk_per_alpha]}")
        if len(valid_alphas) > 0:
            if fine_alpha_candidates.dim() == 0:
                # 0 维张量 → 转换为包含单个元素的 1 维张量
                fine_alpha_candidates = fine_alpha_candidates.unsqueeze(0)
            if fine_risk_per_alpha.dim() == 0:
                # 0 维张量 → 转换为包含单个元素的 1 维张量
                fine_risk_per_alpha = fine_risk_per_alpha.unsqueeze(0)
            logging.info(f"精细搜索alpha列表：{fine_alpha_candidates.cpu().tolist()}")
            logging.info(f"对应risk列表（精细）：{[round(r.item(), 4) for r in fine_risk_per_alpha]}")
        logging.info(f"最终最优alpha：{best_alpha} → 对应risk：{best_risk:.4f}")

        return best_hidden


    def forward_search(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        start_index: Optional[int] = None,
    ) -> Union[Tuple, CausalLMOutputWithPast]:

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        # decoder outputs consists of (dec_features, layer_state, dec_hidden, dec_attn)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            cache_position=cache_position,
        )

        hidden_states = outputs[0]

        ### only last token
        # import pdb; pdb.set_trace()
        if start_index is not None:
            # import pdb; pdb.set_trace()
            hidden_states[:, start_index:, :] = self.search_hidden_states(hidden_states[:,start_index:,:].detach().clone())
        else:
            hidden_states[:,-1:,:] = self.search_hidden_states(hidden_states[:,-1:,:].detach().clone())


        # print(f"hidden_states[:,-1:,:] is {hidden_states[:,-1:,:]}")

        if self.config.pretraining_tp > 1:
            lm_head_slices = self.lm_head.weight.split(self.vocab_size // self.config.pretraining_tp, dim=0)
            logits = [F.linear(hidden_states, lm_head_slices[i]) for i in range(self.config.pretraining_tp)]
            logits = torch.cat(logits, dim=-1)
        else:
            logits = self.lm_head(hidden_states)
        logits = logits.float()

        loss = None
        if labels is not None:
            # Shift so that tokens < n predict n
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            # Flatten the tokens
            loss_fct = CrossEntropyLoss()
            shift_logits = shift_logits.view(-1, self.config.vocab_size)
            shift_labels = shift_labels.view(-1)
            # Enable model parallelism
            shift_labels = shift_labels.to(shift_logits.device)
            loss = loss_fct(shift_logits, shift_labels)

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def forward_intervention(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        start_index: Optional[int] = None,
    ) -> Union[Tuple, CausalLMOutputWithPast]:

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        # decoder outputs consists of (dec_features, layer_state, dec_hidden, dec_attn)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            cache_position=cache_position,
        )

        hidden_states = outputs[0]

        # import pdb; pdb.set_trace()
        ### only last token


        if start_index is not None:
            hidden_states[:, start_index:, :] = self.steer_hidden_states(hidden_states[:,start_index:,:].detach().clone())
        else:
            hidden_states[:,-1:,:] = self.steer_hidden_states(hidden_states[:,-1:,:].detach().clone())
        # print(f"hidden_states[:,-1:,:] is {hidden_states[:,-1:,:]}")

        if self.config.pretraining_tp > 1:
            lm_head_slices = self.lm_head.weight.split(self.vocab_size // self.config.pretraining_tp, dim=0)
            logits = [F.linear(hidden_states, lm_head_slices[i]) for i in range(self.config.pretraining_tp)]
            logits = torch.cat(logits, dim=-1)
        else:
            logits = self.lm_head(hidden_states)
        logits = logits.float()

        loss = None
        if labels is not None:
            # Shift so that tokens < n predict n
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            # Flatten the tokens
            loss_fct = CrossEntropyLoss()
            shift_logits = shift_logits.view(-1, self.config.vocab_size)
            shift_labels = shift_labels.view(-1)
            # Enable model parallelism
            shift_labels = shift_labels.to(shift_logits.device)
            loss = loss_fct(shift_logits, shift_labels)

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


    def steer_hidden_states(self, hidden_states):
        raw_decive = hidden_states.device
        raw_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(dtype=torch.float32)
        hidden_states_steer = hidden_states.detach().clone() + self.alpha * self.direction
        hidden_states = hidden_states_steer.to(device=raw_decive, dtype=raw_dtype)
        return hidden_states

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        start_index: Optional[int] = None,
    ) -> Union[Tuple, CausalLMOutputWithPast]:

        if self.forward_mode == "base":
            return self.forward_base(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
                cache_position=cache_position,
            )
        elif self.forward_mode == "reward_train" or self.forward_mode == "reward_eval":
            return self.forward_reward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
                cache_position=cache_position,
            )

        elif self.forward_mode == "reward_guide":
            return self.forward_guide(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
                cache_position=cache_position,
                start_index=start_index,
            )

        elif self.forward_mode == "intervention":
            return self.forward_intervention(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
                cache_position=cache_position,
                start_index=start_index,
            )
        elif self.forward_mode == "search":
            return self.forward_search(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
                cache_position=cache_position,
                start_index=start_index,
            )

    def forward_reward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        r"""
        Args:
            labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
                Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,
                config.vocab_size]` or -100 (see `input_ids` docstring). Tokens with indices set to `-100` are ignored
                (masked), the loss is only computed for the tokens with labels in `[0, ..., config.vocab_size]`.

        Returns:

        Example:

        ```python
        >>> from transformers import AutoTokenizer, LlamaForCausalLM

        >>> model = LlamaForCausalLM.from_pretrained("meta-llama/Llama-2-7b-hf")
        >>> tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-hf")

        >>> prompt = "Hey, are you conscious? Can you talk to me?"
        >>> inputs = tokenizer(prompt, return_tensors="pt")

        >>> # Generate
        >>> generate_ids = model.generate(inputs.input_ids, max_length=30)
        >>> tokenizer.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        "Hey, are you conscious? Can you talk to me?\nI'm not conscious, but I can talk to you."
        ```"""
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        # decoder outputs consists of (dec_features, layer_state, dec_hidden, dec_attn)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            cache_position=cache_position,
        )

        hidden_states = outputs[0]
        logits = self.score(hidden_states) ### reward of representation rather than prediction

        loss = None

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def optimize_hidden_states_with_reward(self, hidden_states):
        #### use the reward model to optimize the hidden states
        ### hidden_states is the last token of [:,-1,:]
        raw_decive = hidden_states.device
        raw_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(dtype=torch.float32)

        # hidden_states_opt = hidden_states.detach().clone() # also need to set the hidden states to be requires_grad=True
        # hidden_states_opt.requires_grad = True
        # hidden_states_opt = hidden_states_opt.to(device=next(self.score.parameters()).device)
        reward = self.score(hidden_states.detach().clone())         # Compute the function value at current x
        reward_gap = self.pos_mean.to(dtype=reward.dtype, device=reward.device) - reward
        reward_gap = -reward_gap * 3
        mask = (reward_gap > 0).float()
        logging.info(f"mask: {mask.shape}") #  reward_gap is [1, token_seq, 1]
        # import pdb; pdb.set_trace()
        adjustment = self.direction * reward_gap * mask
        hidden_states_opt = hidden_states.detach().clone() + adjustment

        reward_after = self.score(hidden_states_opt.detach().clone())
        logging.info(f"reward before: {reward.mean().item()}, reward gap: {reward_gap.mean().item()}, reward after: {reward_after.mean().item()}")


        hidden_states_opt.requires_grad = True
        hidden_states_opt = hidden_states_opt.to(device=next(self.score.parameters()).device)


        optimizer = torch.optim.SGD([hidden_states_opt], lr=self.guide_lr)  # Using Adam optimizer to update x

        def regularization_loss(hidden_states_opt, hidden_states, lambda_reg=0.01):
            return lambda_reg * torch.norm(hidden_states_opt - hidden_states, p=2)



        with torch.enable_grad():
            for iteration in range(self.guide_epochs):  # Run for a number of iterations
                optimizer.zero_grad()   # Clear previous gradients
                ### direciton first move

                reward = self.score(hidden_states_opt)

                if self.debug_flag == 1:
                    logging.info(f"Epoch {iteration}, reward: {reward.mean().item()}")
                    # self.debug_flag = 0
                # reward_clip = clip_reward(reward)
                # smooth_reward_value = smooth_reward(reward)
                # print(f"Epoch {iteration}: Reward {reward}, Smooth Reward {smooth_reward_value}")
                if self.l2_loss:
                    regular_loss = regularization_loss(hidden_states_opt, hidden_states)
                else:
                    regular_loss = 0
                # import pdb; pdb.set_trace()
                loss = -reward.mean() + regular_loss         # Negate the output to convert maximization problem to minimization
                loss.backward()         # Compute gradients with respect to x
                optimizer.step()        # Update x
                if self.optimize_log:
                    logging.info(f"Epoch {iteration}, reward: {reward.mean().item()}, loss: {loss.item()}")
                print(f"Epoch {iteration}, reward: {reward.mean().item()}, loss: {loss.item()}")

        self.optimize_log = False
        hidden_states = hidden_states_opt.detach().clone()  # Update the hidden states with the optimized x
        hidden_states = hidden_states.to(device=raw_decive, dtype=raw_dtype)

        #### use the reward model to optimize the hidden states
        return hidden_states


if __name__ == "__main__":
    # llama_path = "/mnt/ssd1/yisong/llm_data/argsearch/llama-7b-sft-float32"
    llama_path = "/mnt/ssd1/yisong/llm_data/meta-llama/llama-7b-hf"
    model = LlamaForCausalLMWithARRM.from_pretrained(llama_path, device_map="auto", torch_dtype=torch.bfloat16)

    import pdb; pdb.set_trace()
