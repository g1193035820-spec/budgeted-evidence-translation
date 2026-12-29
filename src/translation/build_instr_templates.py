"""Build question-language instruction templates for the instruction-language mechanism experiment.

Translates the natural-language instruction sentences of the multilingual QA prompt into each of the
23 non-English question languages with the same frozen NLLB-200-distilled-600M model (greedy, CPU so
it does not contend with the GPU reader pipeline). The JSON output-schema sentences are kept in
English verbatim so that the output format is identical across languages and any difference is
attributable to the instruction language only.

Saves runs/<RUN>/instr_templates.json : {lang: {system, passages, question_prefix}}
"""
from src.common.common import RXTRACE
import json
import os
from pathlib import Path

RX = RXTRACE
import torch
import transformers as hf

from src.common.common import RUN, load, require, save, sha
from src.inference.answer_v3 import LANG_NAMES
from src.translation.translate import CODES

BASE = RX / 'cache/models/nllb'

S_INSTR = (
    'You are a precise multi-hop question answering assistant. '
    'Candidate passages may be in English or other languages. '
    'Each sentence starts with an ID tag such as [p00.0]. '
    'Answer the question concisely in the SAME language as the original question, using only the given passages. '
    'List ALL supporting sentence IDs required across every hop of the reasoning chain '
    '(both the bridge/linking sentence(s) and the final answer sentence(s), typically 2 to 4 IDs).'
)
S_SCHEMA = (
    'Respond ONLY with a single valid JSON object using this exact schema: '
    '{"answer": "<short answer in the original question language>", "support": ["p00.0", "p01.2"]}'
)
S_PASSAGES = 'Passages:'
S_RETURN = (
    'Return ONLY a valid JSON object with keys "answer" (short answer span in {lang_name}, no explanation) '
    'and "support" (list of ALL multi-hop supporting sentence IDs, e.g. ["p00.0", "p03.1"]).'
)


@torch.inference_mode()
def main():
    torch.set_num_threads(6)
    tok = hf.AutoTokenizer.from_pretrained(BASE, local_files_only=True, use_fast=True)
    state = torch.load(BASE / 'pytorch_model.bin', map_location='cpu', weights_only=True)
    config = hf.AutoConfig.from_pretrained(BASE, local_files_only=True)
    model = hf.AutoModelForSeq2SeqLM.from_pretrained(None, config=config, state_dict=state, torch_dtype=torch.float32)
    del state
    model.generation_config = hf.GenerationConfig.from_pretrained(BASE, local_files_only=True)
    model.eval()
    tok.src_lang = 'eng_Latn'

    def degenerate(text):
        # repeated character runs (e.g. '文文文文...') or repeated n-grams signal NLLB degeneration
        if any(ch * 8 in text for ch in set(text)):
            return True
        words = text.split()
        for n in (3, 4):
            grams = [tuple(words[i:i + n]) for i in range(max(len(words) - n + 1, 0))]
            if grams and len(set(grams)) < 0.7 * len(grams):
                return True
        return False

    def translate(text, tgt_code):
        enc = tok(text, return_tensors='pt', truncation=False)
        bos = tok.convert_tokens_to_ids(tgt_code)
        for beams, nr in ((4, 4), (1, 2), (2, 6)):
            out = model.generate(**enc, forced_bos_token_id=bos, max_new_tokens=200, num_beams=beams,
                                 no_repeat_ngram_size=nr, do_sample=False)
            dec = tok.decode(out[0], skip_special_tokens=True).strip()
            if not degenerate(dec):
                return dec
        return dec

    # translate sentence by sentence to avoid NLLB degeneration on long inputs
    import re
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', S_INSTR) if s.strip()]
    out = {}
    for lang, code in CODES.items():
        lang_name = LANG_NAMES[lang]
        s1 = ' '.join(translate(s, code) for s in sentences)
        s2 = translate(S_PASSAGES, code)
        s3 = translate(f'Question ({lang_name}):', code)
        out[lang] = dict(system=s1 + ' ' + S_SCHEMA, passages=s2, question_prefix=s3,
                         schema_en=S_SCHEMA, return_en=S_RETURN, degenerate=degenerate(s1))
        print(f'[{lang}] deg={degenerate(s1)} {s2!r} | {s3!r} | {s1[:160]!r}', flush=True)
    save('instr_templates.json', dict(model='facebook/nllb-200-distilled-600M', source_sha=sha(Path(__file__)),
                                      templates=out))
    print('saved instr_templates.json for', len(out), 'languages')


if __name__ == '__main__':
    main()
