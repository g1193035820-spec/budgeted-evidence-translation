"""Visible budget controls for a frozen QA run. Decisions are recomputed on each click."""
import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
from analysis.mechanism.analyze_script_drift import EXP_SCRIPT, script_stats
from analysis.submission import VAL, allocate, read
from src.evaluation.evaluate_v3 import score_answer_ml, uncert_score

CASE = '5adc2e3d554299438c868d6b'
READER = 'mistral7b_4bit'
W, H = 1440, 810
INK = '#102e3b'
TEAL = '#007369'
MUTED = '#516675'
BLUE = '#1e5e90'
MODES = ('原文', '选段翻译', '全部翻译', '批量分配')


class Experiment:
    def __init__(self):
        rows = read(VAL / 'sample.json')
        self.ids = [r['id'] for r in rows]
        self.questions = {r['id']: r for r in rows}
        folder = VAL / ('preds_v3_' + READER)
        self.first = read(folder / 'none.json')['records']
        self.second = read(folder / 'self_para_q.json')['records']
        self.full = read(folder / 'all_q.json')['records']
        self.labels = read(VAL / 'labels.json')
        self.translations = read(VAL / 'mt_q.json')[CASE]
        self.costs = np.array([self.second[q]['mt_src_tokens'] for q in self.ids])
        short = sorted(range(len(rows)), key=lambda i: (self.costs[i], self.ids[i]))
        drift = []
        for row in rows:
            lang = row['question_language']
            ans = self.first[row['id']]['pred_answer']
            drift.append(lang in EXP_SCRIPT and script_stats(ans, lang)[0] == 0)
        self.orders = {
            '短段优先': short,
            '文字失配优先': sorted(short, key=lambda i: not drift[i]),
            '不确定度优先': sorted(short, key=lambda i: -uncert_score(self.first[self.ids[i]])),
        }

    def f1(self, record, q):
        label = self.labels[q]
        return 100 * score_answer_ml(record['pred_answer'], label['answer'], label['question_language'])[1]

    def batch(self, budget):
        results = []
        for name, order in self.orders.items():
            take = allocate(order, self.costs, budget)
            # Join the outcomes only after fixing the allocation for the entire batch.
            scores = [self.f1((self.second if take[i] else self.first)[q], q) for i, q in enumerate(self.ids)]
            results.append((name, int(take.sum()), int(self.costs[take].sum()), float(np.mean(scores))))
        return results

    def case(self, step):
        item = [self.first, self.second, self.full][step][CASE]
        return item, self.f1(item, CASE)


@lru_cache(maxsize=None)
def font(size, bold=False):
    from PIL import ImageFont
    names = ['msyhbd.ttc' if bold else 'msyh.ttc', 'NotoSansCJK-Regular.ttc', 'PingFang.ttc']
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    raise RuntimeError('Install Microsoft YaHei or Noto Sans CJK for graphical mode.')


def button_boxes(mode):
    for i in range(4):
        yield (58+i*222, 130, 264+i*222, 188), ('mode', i)
    if mode == 3:
        for i, budget in enumerate((0, 50, 100, 150, 250)):
            yield (707+134*i, 235, 827+134*i, 293), ('budget', budget)


def screen(exp, mode, budget):
    from PIL import Image, ImageDraw
    im = Image.new('RGB', (W, H), '#edf2f4')
    d = ImageDraw.Draw(im)

    def label(x, y, text, size=26, color=INK, bold=False, anchor='lm'):
        d.text((x, y), str(text), font=font(size, bold), fill=color, anchor=anchor)

    def box(bounds, fill='white'):
        d.rounded_rectangle(bounds, radius=13, fill=fill)

    d.rectangle((0, 0, W, 106), fill=INK)
    label(58, 51, '多语言多跳问答   /   翻译预算实验', 35, 'white', True)
    label(1380, 52, 'Mistral-7B   ·   XHotpotQA 验证集回放', 23, '#c9e8e4', anchor='rm')
    if mode == 3:
        box((58, 211, 1382, 673))
    for coords, (kind, value) in button_boxes(mode):
        active = value == (mode if kind == 'mode' else budget)
        box(coords, TEAL if active else ('white' if kind == 'mode' else '#e9f1f3'))
        x, y, right, bottom = coords
        label((x+right)//2, (y+bottom)//2-1, MODES[value] if kind=='mode' else str(value),
              24, 'white' if active else INK, active, 'mm')
    if mode != 3:
        rec, score = exp.case(mode)
        box((58, 211, 1382, 346))
        label(88, 245, '中文问题     /     验证集第 822 题', 21, TEAL, True)
        label(88, 298, exp.questions[CASE]['question'], 28, INK, True)
        box((58, 367, 835, 676))
        label(88, 409, ('首遍引用', '选段后的译文', '全译后的引用')[mode], 24, MUTED)
        sid = rec['pred_support'][0]
        label(88, 461, sid, 28, TEAL, True)
        if mode == 0:
            label(88, 518, '根据首遍输出的句子编号定位段落 p00。', 26)
            label(88, 570, '下一步只翻译该段，保留其他候选段原文。', 25)
        else:
            excerpt = exp.translations[sid]['text']
            lines = []
            for char in excerpt:
                if not lines or d.textlength(lines[-1]+char, font=font(24)) > 695:
                    lines.append('')
                lines[-1] += char
            for j, line in enumerate(lines[:3]):
                label(88, 510+j*36, line, 24)
        label(88, 638, f"已译 {rec['mt_paragraphs']} 段    /    消耗 {rec['mt_src_tokens']} 个源词元", 24, BLUE, True)
        box((855, 367, 1382, 676))
        label(887, 410, '阅读器答案', 24, MUTED)
        label(887, 476, rec['pred_answer'], 38, INK, True)
        label(887, 552, '参考答案     '+exp.labels[CASE]['answer'], 24)
        label(887, 625, f'答案 F1      {score:.2f}', 29, TEAL, True)
        note = ('首遍直接阅读原文，模型引用了 p00 段中的一句话。',
                '只翻译 p00 后，阅读器找到了成立日期。答案正确，但引用仍未覆盖完整证据链。',
                '同一道题全译花费了 719 个词元，阅读器再次选错日期。单题结果需要结合全样本解读。')[mode]
    else:
        results = exp.batch(budget)
        label(90, 263, '每题平均上限（源词元）', 27, INK, True)
        label(90, 334, f'总额度  {len(exp.ids)*budget:,}    /    960 题    /    首遍引用选段', 22, MUTED)
        for x, title in [(90, '分配规则'), (388, '二次阅读题数'), (670, '已用源词元'), (972, '答案 F1')]:
            label(x, 398, title, 21, MUTED)
        for i, (name, n, spent, score) in enumerate(results):
            y = 465 + i * 77
            d.line((90, y-37, 1345, y-37), fill='#dce6ea', width=2)
            label(90, y, name, 26, INK, True)
            label(388, y, n, 26)
            label(670, y, f'{spent:,}', 26)
            label(972, y, f'{score:.2f}', 26, TEAL, True)
            d.rectangle((1090,y-8,1330,y+8),fill='#e0ebed')
            d.rectangle((1090,y-8,1090+score*8,y+8),fill=TEAL)
        note = '根据源长度决定哪些题可以再读一遍，分配结束后才读取参考答案评分。' if budget < 200 else '额度足够时，三种排序都能覆盖全部有翻译需求的题目，得分趋同。'
    box((58, 701, 1382, 778), '#d9ebe7')
    label(89, 739, note, 24, INK)
    return im


def record(exp, output):
    import imageio_ffmpeg
    from PIL import ImageDraw
    path = Path(output)
    path.parent.mkdir(exist_ok=True, parents=True)
    fps = 10
    frames = imageio_ffmpeg.write_frames(str(path), (W, H), fps=fps, codec='libx264',
                                        output_params=['-movflags', '+faststart'], macro_block_size=2)
    frames.send(None)
    steps = [(0, 0, 7), (1, 0, 8), (2, 0, 8), (3, 0, 5), (3, 50, 6), (3, 150, 6), (3, 250, 6)]
    try:
        for mode, budget, seconds in steps:
            canvas = screen(exp, mode, budget)
            for i in range(seconds*fps):
                im = canvas.copy()
                d = ImageDraw.Draw(im)
                d.rectangle((58, 793, 58+1324*(i+1)/(seconds*fps), 797), fill=TEAL)
                if i < 9:
                    target = ('mode', mode) if mode < 3 or budget == 0 else ('budget', budget)
                    for coords, event in button_boxes(mode):
                        if event == target:
                            d.rounded_rectangle(coords, radius=13, outline='#e8ac4d', width=4)
                frames.send(im.tobytes())
    finally:
        frames.close()


def gui(exp):
    import tkinter as tk
    from PIL import ImageTk
    root = tk.Tk()
    root.title('翻译预算实验')
    scale = min(1, root.winfo_screenwidth()*0.9/W, root.winfo_screenheight()*0.85/H)
    view = tk.Label(root, borderwidth=0, cursor='hand2')
    view.pack()
    mode, budget = 0, 50

    def draw():
        img = screen(exp, mode, budget).resize((int(W*scale), int(H*scale)))
        view.image = ImageTk.PhotoImage(img)
        view.configure(image=view.image)

    def click(event):
        nonlocal mode, budget
        for (x, y, right, bottom), (kind, value) in button_boxes(mode):
            if x <= event.x/scale <= right and y <= event.y/scale <= bottom:
                if kind == 'mode':
                    mode = value
                else:
                    budget = value
                draw()
                break

    view.bind('<Button-1>', click)
    draw()
    root.mainloop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--budget', type=int, help='Batch MT cap per item')
    action.add_argument('--video', type=Path, help='Write the scripted run to MP4')
    args = parser.parse_args()
    exp = Experiment()
    if args.budget is not None:
        if args.budget < 0:
            parser.error('Use a nonnegative budget')
        print('策略 / 二次阅读题数 / 总源词元 / 答案 F1')
        for rule, count, spent, score in exp.batch(args.budget):
            print(rule, count, spent, round(score, 4))
    elif args.video:
        record(exp, args.video)
    else:
        gui(exp)


if __name__ == '__main__':
    main()
