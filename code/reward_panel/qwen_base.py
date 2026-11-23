"""Qwen3-VL wrapper used by TOPReward / GVL / D&A / yes-no / RoboReward scorers (venv: topreward_env)."""
import os, torch, numpy as np
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from qwen_vl_utils import process_vision_info
FPS = 2.0

class Qwen:
    def __init__(self, model_id):
        ng = torch.cuda.device_count()
        kw = dict(device_map="auto", max_memory={i: "44GiB" for i in range(ng)}) if ng > 1 else dict(device_map={"": "cuda"})
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(model_id, dtype=torch.bfloat16, attn_implementation="sdpa", **kw).eval()
        self.proc = AutoProcessor.from_pretrained(model_id); self.tok = self.proc.tokenizer; self.ngpu = ng
        self.dev = "cuda:0"

    def _inputs(self, content, text_suffix=None, add_generation_prompt=True, drop_eos=False):
        msgs = [{"role": "user", "content": content}]
        chat = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_generation_prompt)
        if drop_eos: chat = chat.split(self.tok.eos_token)[0]
        if text_suffix: chat = chat + text_suffix
        imgs, vids, vk = process_vision_info(msgs, image_patch_size=16, return_video_kwargs=True, return_video_metadata=True)
        kw = {}
        if imgs: kw["images"] = imgs
        if vids:
            v, md = zip(*vids); kw.update(videos=list(v), video_metadata=list(md))
        return self.proc(text=[chat], return_tensors="pt", do_resize=False, **kw, **(vk or {})).to(self.dev)

    @torch.no_grad()
    def next_logprobs(self, content, text_suffix):
        """direct prompt scoring: chat prefix with end-of-turn removed (as TOPReward), then text; log-probs of next token"""
        inp = self._inputs(content, text_suffix, add_generation_prompt=False, drop_eos=True)
        return torch.log_softmax(self.model(**inp).logits[0, -1].float(), -1)

    @torch.no_grad()
    def generate(self, content, max_new_tokens=64, do_sample=False, temperature=0.7, scores=False):
        inp = self._inputs(content)
        kw = dict(max_new_tokens=max_new_tokens, do_sample=do_sample)
        if do_sample: kw["temperature"] = temperature
        if scores: kw.update(output_scores=True, return_dict_in_generate=True)
        out = self.model.generate(**inp, **kw)
        seq = out.sequences if scores else out
        txt = self.tok.decode(seq[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        return (txt, out.scores, seq[0, inp["input_ids"].shape[1]:]) if scores else txt

    @torch.no_grad()
    def generate_batch(self, contents, max_new_tokens=64):
        """greedy batched generation; contents = list of content lists (images/text); left padded"""
        self.tok.padding_side = "left"
        chats, imgs_all = [], []
        for content in contents:
            msgs = [{"role": "user", "content": content}]
            chats.append(self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            imgs, _, _ = process_vision_info(msgs, image_patch_size=16, return_video_kwargs=True, return_video_metadata=True)
            if imgs: imgs_all += list(imgs)
        kw = dict(images=imgs_all) if imgs_all else {}
        inp = self.proc(text=chats, return_tensors="pt", padding=True, do_resize=False, **kw).to(self.dev)
        out = self.model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False)
        L = inp["input_ids"].shape[1]
        return [self.tok.decode(o[L:], skip_special_tokens=True) for o in out]
