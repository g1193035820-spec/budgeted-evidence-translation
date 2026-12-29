"""Render four manuscript figures from the verified numerical reports."""
import os

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator
import numpy as np

from analysis.submission import MODELS, OUT, read

NAMES = ['Qwen 1.5B', 'Qwen 3B', 'Qwen 7B', 'Mistral 7B']
COLORS = ['#20394b', '#007273', '#904430', '#666666']
WIDTH = 14.4 / 2.54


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
    mpl.rcParams.update({'font.family': [latin, face], 'font.size': 7.5, 'axes.spines.right': False,
                         'axes.spines.top': False, 'axes.spines.left': False, 'axes.linewidth': .55,
                         'axes.axisbelow': True, 'axes.unicode_minus': False, 'xtick.major.width': .5,
                         'ytick.major.size': 0, 'axes.edgecolor': '#586570', 'grid.color': '#d7dcdf',
                         'grid.linewidth': .45, 'legend.frameon': False})


def save(fig, index):
    target = OUT / 'figures' / f'fig{index}.png'
    target.parent.mkdir(exist_ok=True)
    fig.savefig(target, dpi=360, facecolor='white')
    plt.close(fig)


def alignment(evidence):
    fig, ax = plt.subplots(figsize=(WIDTH, 1.85))
    fig.subplots_adjust(left=.14, bottom=.245, right=.97, top=.83)
    ax.axvline(0, lw=.6, color='#555555')
    ax.grid(axis='x')
    for i, model in enumerate(MODELS):
        for j, (key, label) in enumerate([('alignment', '全样本（960 题）'), ('equal_input', '等源子集（410 题）')]):
            result = evidence[model]['tests'][key]
            value = result['delta']
            low, high = result['ci']
            ax.errorbar(value, 3-i+(.145 if j == 0 else -.145), xerr=[[value-low], [high-value]],
                        capsize=2, color=COLORS[j], marker='o' if j == 0 else 'D',
                        mfc=COLORS[j] if j == 0 else 'white', ms=3.8, elinewidth=1.1,
                        lw=0, label=label if i == 0 else None)
    ax.set(yticks=range(4), yticklabels=NAMES[::-1], xlim=(-.25,16.05), ylim=(-.5,3.5))
    ax.set_xlabel('答案 F1 差值（百分点）', labelpad=2)
    ax.legend(ncol=2, loc='lower center', bbox_to_anchor=(.45,.985), borderaxespad=0)
    save(fig, 1)


def importance():
    data = read(OUT / 'router_audit.json')['group_importance']
    keys = ['1-hop E5 Query-Para Sim', '2-hop Entity Chain & Joint', 'Bridge Entity Title Match',
            'Language & Script Prior', 'LUAR PPL & Fertility']
    labels = ['一跳相似度', '二跳实体及联合特征', '桥接实体标题匹配', '语言与文字先验', '似然及分词密度']
    fig, ax = plt.subplots(figsize=(WIDTH, 2.15))
    fig.subplots_adjust(left=.205, bottom=.205, right=.97, top=.855)
    ax.grid(axis='x')
    ax.axvline(0, color='#586570', lw=.65)
    y = np.arange(len(keys))[::-1]
    for j, (key, label) in enumerate([('drop_ans_top1','答案段'), ('drop_brg_top1','桥接段')]):
        bars = ax.barh(y + (.18 if j == 0 else -.18), [data[k][key] for k in keys], .29,
                       color=COLORS[j], label=label, hatch='' if j == 0 else '////', edgecolor='white', lw=.2)
        ax.bar_label(bars, fmt='%.2f', padding=2, fontsize=7)
    ax.set(yticks=y, yticklabels=labels, xlim=(-6,37), ylim=(-.5,4.5))
    ax.legend(ncol=2, loc='lower center', bbox_to_anchor=(.42,.98), borderaxespad=0)
    ax.set_xlabel('置换前减置换后的首选命中率（百分点）', labelpad=2)
    save(fig, 2)


def budget(evidence):
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 3.24))
    fig.subplots_adjust(left=.105, right=.975, bottom=.16, top=.81, wspace=.19, hspace=.55)
    methods = [('short','短段优先'), ('mismatch','文字失配优先'), ('uncertain','不确定度优先'), ('random','随机均值')]
    for ax, name, model in zip(axes.flat, NAMES, MODELS):
        replay = evidence[model]['replay']['self_para_q']
        limits = sorted(int(b) for b in replay if int(b) <= 300)
        for j, (method, label) in enumerate(methods):
            scores = [replay[str(b)][method]['f1'] for b in limits]
            ax.plot(limits, scores, color=COLORS[j], ls=['-','--','-.',':'][j],
                    marker=['o','s','^','D'][j], lw=1, ms=2.4, label=label)
        ax.set_xticks([30,100,150,200,250,300])
        ax.set_xlim(21,310)
        ax.grid(axis='y')
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        ax.set_title(name, fontsize=8.5, pad=3)
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc='upper center', ncol=4, columnspacing=1.3)
    fig.supylabel('答案 F1（百分制）', x=.012, fontsize=7.5)
    fig.supxlabel('批次平均每题翻译上限（源词元）', y=.018, fontsize=7.5)
    save(fig, 3)


def normalization():
    data = read(OUT / 'research_audit.json')['models']
    fig, ax = plt.subplots(figsize=(WIDTH, 1.96))
    fig.subplots_adjust(left=.115, bottom=.15, right=.985, top=.83)
    ax.grid(axis='y')
    x = np.arange(4)
    for j, (key, label) in enumerate([('raw','原始输出'), ('post','输出归一化')]):
        pairs = [data[m]['OLN'] for m in MODELS]
        gains = [pair['all_q'][key]-pair['all_en'][key] for pair in pairs]
        bars = ax.bar(x+(-.18 if j == 0 else .18), gains, .32, color=COLORS[j], label=label,
                      hatch='' if j == 0 else '////', edgecolor='white', lw=.2)
        ax.bar_label(bars, fmt='%.2f', padding=2)
    ax.set(xticks=x, xticklabels=NAMES, ylim=(0,10), ylabel='译向增益（百分点）')
    ax.legend(ncol=2, loc='lower center', bbox_to_anchor=(.5,.99), borderaxespad=0)
    save(fig, 4)


def main():
    configure_fonts()
    evidence = read(OUT / 'evidence.json')
    alignment(evidence)
    importance()
    budget(evidence)
    normalization()


if __name__ == '__main__':
    main()
