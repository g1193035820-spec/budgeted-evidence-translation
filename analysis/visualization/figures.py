"""Render four manuscript figures from the verified numerical reports."""
import os

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator
import numpy as np

from analysis.submission import MODELS, OUT, VAL, read

NAMES = ['Qwen2.5-1.5B', 'Qwen2.5-3B', 'Qwen2.5-7B', 'Mistral-7B']
PALETTE = ['#257de0', '#f47230', '#00b894', '#6a4ce2']
SINGLE = 8.06 / 2.54
DOUBLE = 16.85 / 2.54
FIGURES = OUT / 'figures'


def configure_fonts():
    custom = os.environ.get('BET_FONT')
    if custom:
        font_manager.fontManager.addfont(custom)
        face = font_manager.FontProperties(fname=custom).get_name()
    else:
        available = {font.name for font in font_manager.fontManager.ttflist}
        choices = ['SimSun', 'Noto Serif CJK SC', 'Noto Sans CJK SC', 'Microsoft YaHei', 'Songti SC', 'PingFang SC']
        face = next((name for name in choices if name in available), None)
    if not face:
        raise RuntimeError('Install a Chinese font or set BET_FONT to a CJK font file.')
    latin = 'Times New Roman' if any(f.name == 'Times New Roman' for f in font_manager.fontManager.ttflist) else 'DejaVu Serif'
    mpl.rcParams.update({
        'font.family': [latin, face], 'font.size': 7.5, 'hatch.linewidth': .4,
        'axes.spines.right': False, 'axes.spines.top': False, 'axes.spines.left': True,
        'axes.edgecolor': 'black', 'axes.linewidth': .85, 'axes.labelpad': 2.5,
        'xtick.major.width': .8, 'xtick.major.size': 2.7, 'xtick.major.pad': 2.5,
        'ytick.major.width': .8, 'ytick.major.size': 2.7, 'ytick.major.pad': 2.5,
        'legend.frameon': False, 'legend.borderpad': .1, 'legend.handlelength': 1.6,
        'legend.handletextpad': .55, 'legend.borderaxespad': .32,
    })


def save(fig, index, folder=FIGURES):
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f'fig{index}.png', dpi=600, facecolor='white')
    plt.close(fig)


def alignment(data, folder=FIGURES):
    fig, ax = plt.subplots(figsize=(SINGLE, 5.85 / 2.54))
    fig.subplots_adjust(left=.243, right=.971, top=.852, bottom=.205)
    for i, model in enumerate(MODELS):
        for j, (key, name) in enumerate([('alignment', '全样本（960题）'), ('equal_input', '等源子集（410题）')]):
            test = data[model]['tests'][key]
            value = test['delta']
            low, high = test['ci']
            ax.errorbar(value, 3-i+(.16 if j == 0 else -.16), xerr=[[value-low], [high-value]],
                        label=name if i == 0 else None, color=PALETTE[j], marker=['o', 'D'][j],
                        mfc=[PALETTE[0], 'white'][j], ms=4.4, elinewidth=1.2, lw=0, capsize=2.5)
    ax.set(yticks=range(4), yticklabels=NAMES[::-1], xticks=range(0,17,2), xlim=(0,16), ylim=(-.55,3.55))
    ax.set_xlabel('答案 F1 增益（百分点）', labelpad=2)
    fig.legend(loc='upper center', ncol=2, columnspacing=1.1, handlelength=1.8, handletextpad=.55)
    save(fig, 1, folder)


def importance(folder=FIGURES):
    data = read(OUT / 'router_audit.json')['group_importance']
    ablation = read(VAL / 'supplement/feature_ablation.json')
    groups = [('1-hop E5 Query-Para Sim', '一跳相似度'),
              ('2-hop Entity Chain & Joint', '二跳关联'),
              ('Bridge Entity Title Match', '标题匹配'),
              ('Language & Script Prior', '语言与文字'),
              ('LUAR PPL & Fertility', '似然与分词密度')]
    fig = plt.figure(figsize=(DOUBLE, 8.83 / 2.54))
    left = fig.add_axes([.136, .21, .401, .68])
    right = fig.add_axes([.643, .21, .346, .68])
    y = np.arange(len(groups))[::-1]
    for j, (key, label) in enumerate([('drop_ans_top1', '答案段'), ('drop_brg_top1', '桥接段')]):
        vals = [data[k][key] for k, _ in groups]
        bars = left.barh(y + (.214 if j == 0 else -.214), vals, height=.36,
                         edgecolor='black', linewidth=.35, color=PALETTE[j], label=label,
                         hatch='///' if j else None)
        # Retain negative effects and place their labels beyond the left end.
        labels = [f'{v:.2f}'.replace('-', '−') for v in vals]
        left.bar_label(bars, labels=labels, padding=2)
    left.axvline(0, color='black', lw=.85)
    left.set(yticks=y, yticklabels=[name for _, name in groups], ylim=(-.55, 4.55),
             xlim=(-10, 40), xticks=range(-10, 41, 10), xlabel='首选命中率降幅（百分点）')
    left.legend(loc='lower center', bbox_to_anchor=(.5, 1.01), ncol=2, columnspacing=1.8)
    variants = [('full', '完整RALA'), ('no_ppl', '去似然与\n分词密度'),
                ('native', '原文选段'), ('no_entity', '去实体')]
    rates = [100 * ablation[k]['scores']['both_in_pair'] for k, _ in variants]
    bars = right.bar(range(4), rates, width=.60, color=PALETTE, edgecolor='black', linewidth=.45)
    right.bar_label(bars, fmt='%.2f', padding=2)
    right.set(xticks=range(4), xticklabels=[name for _, name in variants],
              ylim=(0, 40), yticks=range(0, 41, 10), ylabel='双段命中率（%）')
    fig.text(.286, .013, '（a）特征组置换', ha='center', fontsize=7.5)
    fig.text(.809, .013, '（b）特征消融与原文选段', ha='center', fontsize=7.5)
    save(fig, 2, folder)


def budget(data, folder=FIGURES):
    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE, 11.80 / 2.54))
    fig.subplots_adjust(left=.081, right=.98, bottom=.105, top=.89, wspace=.165, hspace=.36)
    methods = [('short', '短段优先', 'o', '-'), ('mismatch', '文字失配优先', 's', '--'),
               ('uncertain', '不确定度优先', '^', '-.'), ('random', '随机顺序均值', 'D', ':')]
    for ax, name, model in zip(axes.flat, NAMES, MODELS):
        replay = data[model]['replay']['self_para_q']
        limits = sorted(int(b) for b in replay if int(b) <= 300)
        for j, (method, label, mark, style) in enumerate(methods):
            scores = [replay[str(b)][method]['f1'] for b in limits]
            ax.plot(limits, scores, color=PALETTE[j], linestyle=style, marker=mark,
                    markerfacecolor='white' if j in (1, 3) else PALETTE[j],
                    markeredgewidth=.85, lw=1.15, ms=3.7, label=label, zorder=5-j)
        ax.set(xticks=limits, xlim=(22, 308))
        ax.margins(y=.095)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        ax.set_title(name, fontsize=7.5, fontweight='bold', pad=3.5)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc='upper center', ncol=4,
               columnspacing=2.1, handlelength=2.6, fontsize=7.5)
    fig.supylabel('答案 F1（百分制）', x=.012, fontsize=7.5)
    fig.supxlabel('平均每题翻译预算（源词元）', y=.008, fontsize=7.5)
    save(fig, 3, folder)


def normalization(folder=FIGURES):
    data = read(OUT / 'research_audit.json')['models']
    fig, ax = plt.subplots(figsize=(SINGLE, 6.80 / 2.54))
    fig.subplots_adjust(left=.153, right=.985, bottom=.128, top=.857)
    pairs = [data[m]['OLN'] for m in MODELS]
    for j, (key, label) in enumerate([('raw', '原始输出'), ('post', '答案回译后')]):
        gains = [p['all_q'][key] - p['all_en'][key] for p in pairs]
        bars = ax.bar(np.arange(4) + (-.198 if j == 0 else .198), gains, width=.35,
                      color=PALETTE[j], label=label, edgecolor='black', linewidth=.45,
                      hatch='///' if j else None)
        ax.bar_label(bars, fmt='%.2f', padding=1.6)
    ax.set(xticks=range(4), xticklabels=['Q1.5', 'Q3', 'Q7', 'M7'], ylim=(0, 10),
           yticks=range(0, 11, 2), ylabel='答案 F1 增益（百分点）')
    fig.legend(loc='upper center', ncol=2, columnspacing=1.8)
    save(fig, 4, folder)


def main(folder=FIGURES):
    configure_fonts()
    evidence = read(OUT / 'evidence.json')
    alignment(evidence, folder)
    importance(folder)
    budget(evidence, folder)
    normalization(folder)


if __name__ == '__main__':
    main()
