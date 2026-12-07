"""SFT dataset whose sequences match the RL runs' format exactly.

verl's SFTDataset templates the prompt as a single user message (no system prompt, thinking not
switched off), and MultiTurnSFTDataset templates each message alone, which drops Qwen3's empty
<think></think> block. RL rollouts were: chat template of [system, user] with
add_generation_prompt=True, enable_thinking=False (prompt ending in "<think>\n\n</think>\n\n"),
then the response tokens and <|im_end|>. This class builds exactly that and puts the loss on the
response tokens and <|im_end|> only.
Columns: system, prompt (user message), response (gold IDoc).
"""
import torch
from verl.utils.dataset.sft_dataset import SFTDataset
from verl.utils.model import compute_position_id_with_mask


class OrdersSFTDataset(SFTDataset):
    def _read_files_and_tokenize(self):
        super()._read_files_and_tokenize()  # applies max_samples / shuffle / seed to self.dataframe
        self.systems = self.dataframe["system"].tolist()

    def prompt_str(self, item):
        msgs = [{"role": "system", "content": self.systems[item]}, {"role": "user", "content": self.prompts[item]}]
        return self.tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False,
                                                  enable_thinking=False)

    def __getitem__(self, item):
        tok = self.tokenizer
        p = tok(self.prompt_str(item), return_tensors="pt", add_special_tokens=False)
        r = tok(self.responses[item] + tok.eos_token, return_tensors="pt", add_special_tokens=False)
        prompt_ids, response_ids = p["input_ids"][0], r["input_ids"][0]
        input_ids = torch.cat((prompt_ids, response_ids))
        attention_mask = torch.ones_like(input_ids)
        n = input_ids.shape[0]
        if n > self.max_length:
            raise ValueError(f"sequence of {n} tokens exceeds max_length {self.max_length}")
        pad = self.max_length - n
        input_ids = torch.cat((input_ids, torch.full((pad,), tok.pad_token_id, dtype=input_ids.dtype)))
        attention_mask = torch.cat((attention_mask, torch.zeros(pad, dtype=attention_mask.dtype)))
        position_ids = compute_position_id_with_mask(attention_mask)
        # loss_mask[k] = 1: token k is a target. fsdp_sft_trainer pairs labels input_ids[:, 1:] with
        # loss_mask[:, 1:], so the mask is indexed by the target token, not by the predicting position.
        # (The first runs, sft-xml-s1..s3, used [P - 1, n - 1): <|im_end|> was never a target, see README.)
        loss_mask = torch.zeros_like(attention_mask)
        loss_mask[prompt_ids.shape[0]: n] = 1
        return {"input_ids": input_ids, "attention_mask": attention_mask,
                "position_ids": position_ids, "loss_mask": loss_mask}
