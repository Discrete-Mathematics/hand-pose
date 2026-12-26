"""答辩 PPT / 毕业论文高清图表与实验数据汇总生成脚本。

读取 `metrics.json`、`weights/gesture_metrics.json`、`reports/*.json`、
`logs/train_stage14.log`、`logs/train_stage56.log`，自动解析每一轮的 Loss、
验证指标与消融对比数据，输出：
  1. reports/training_history.json         （结构化逐轮训练记录）
  2. reports/ppt_summary.md                （可直接复制进论文/PPT 的 Markdown 表格）
  3. reports/charts/fig1_gesture_comparison.png
  4. reports/charts/fig2_confusion_matrix.png
  5. reports/charts/fig3_gcn_training_curve.png
  6. reports/charts/fig4_wilor_training_curves.png
  7. reports/charts/fig5_ablation_mpjpe.png
  8. reports/charts/fig6_speed_accuracy_pareto.png

用法（数据更新后重新运行一次即可自动刷新全部图表）：
  python scripts/plot_ppt_charts.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / 'reports'
CHARTS = REPORTS / 'charts'
LOGS = ROOT / 'logs'
WEIGHTS = ROOT / 'weights'

# 现代 PPT 配色（低饱和、高对比、投影清晰）
C_NAVY = '#1E3A5F'
C_BLUE = '#2E7DD1'
C_TEAL = '#14A38B'
C_AMBER = '#E69F00'
C_CORAL = '#D9534F'
C_SLATE = '#8C9BA5'
C_PURPLE = '#6C5CE7'


def setup_style() -> None:
    plt.rcParams['font.sans-serif'] = [
        'Microsoft YaHei', 'SimHei', 'PingFang SC', 'Noto Sans CJK SC', 'DejaVu Sans'
    ]
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['figure.facecolor'] = 'white'
    plt.rcParams['axes.facecolor'] = '#FAFBFC'
    plt.rcParams['axes.edgecolor'] = '#CBD5E1'
    plt.rcParams['axes.grid'] = True
    plt.rcParams['grid.color'] = '#E2E8F0'
    plt.rcParams['grid.linestyle'] = '--'
    plt.rcParams['grid.linewidth'] = 0.8
    plt.rcParams['savefig.dpi'] = 300
    plt.rcParams['savefig.bbox'] = 'tight'


def parse_gcn_log(log_path: Path) -> list[dict]:
    if not log_path.exists():
        return []
    raw = log_path.read_bytes()
    if raw.startswith((b'\xff\xfe', b'\xfe\xff')):
        text = raw.decode('utf-16', errors='ignore')
    else:
        text = raw.decode('utf-8', errors='ignore')
    pattern = re.compile(
        r'Epoch\s+(\d+)/(\d+)\s*\|\s*train_loss=([0-9.]+)\s*\|\s*val_acc=([0-9.]+)'
        r'(?:\s*\|\s*val_macro=([0-9.]+))?\s*\|\s*best=([0-9.]+)'
    )
    rows = []
    for m in pattern.finditer(text):
        ep, total, loss, val_acc, val_macro, best = m.groups()
        if int(total) == 80 or not rows or int(ep) > rows[-1]['epoch']:
            row = {
                'epoch': int(ep),
                'total': int(total),
                'train_loss': float(loss),
                'val_acc': float(val_acc),
                'best_acc': float(best),
            }
            if val_macro is not None:
                row['val_macro_acc'] = float(val_macro)
            rows.append(row)
        elif int(ep) <= rows[-1]['epoch']:
            break
    return rows


def parse_wilor_log(log_path: Path) -> dict[str, dict]:
    if not log_path.exists():
        return {}
    text = log_path.read_text(encoding='utf-8', errors='ignore')
    exp_labels = [
        'Exp-A (LoRA)',
        'Exp-B (+域增强/骨长)',
        'Exp-C (+5视角蒸馏)',
    ]
    blocks = re.split(r'加载 WiLoR-mini 起点权重:', text)[1:]
    runs: dict[str, dict] = {}
    ep0_re = re.compile(r'Epoch\s+0\s*\|\s*初始内部验证集 MPJPE\s*=\s*([0-9.]+)\s*mm')
    ep_re = re.compile(
        r'Epoch\s+(\d+)/(\d+)\s*\|\s*loss=([0-9.]+)\s*\|\s*val_mpjpe=([0-9.]+)\s*mm\s*\|\s*([0-9.]+)s(\s*\[BEST\])?'
    )
    for idx, blk in enumerate(blocks):
        if idx >= len(exp_labels):
            name = f'Exp-{idx + 1}'
        else:
            name = exp_labels[idx]
        m0 = ep0_re.search(blk)
        ep0 = float(m0.group(1)) if m0 else None
        epochs = []
        for m in ep_re.finditer(blk):
            ep, total, loss, val_mm, sec, best_tag = m.groups()
            epochs.append({
                'epoch': int(ep),
                'total': int(total),
                'loss': float(loss),
                'val_mpjpe_mm': float(val_mm),
                'elapsed_sec': float(sec),
                'is_best': bool(best_tag),
            })
        runs[name] = {'epoch0_val_mpjpe_mm': ep0, 'epochs': epochs}
    return runs


def plot_fig1_gesture_comparison(base_m: dict | None, gcn_m: dict | None, fair_m: dict | None = None) -> bool:
    if fair_m and fair_m.get('model_version') == 'v3' and 'backends' in fair_m:
        cats = ['5类总体', 'OK', 'Rock\n(石头)', 'Paper\n(布)', 'Scissors\n(剪刀)', 'Other\n(OOD拒识)']
        keys = ['OK', 'Rock', 'Paper', 'Scissors']
        n_tgt = fair_m.get('total_target', 729)
        n_oth = fair_m.get('total_other', 261)
        n_tot = fair_m.get('total_test', 990)

        fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.7), sharey=True)
        panel_specs = [
            ('mediapipe', '(a) MediaPipe 骨架 (轻量化模式, N=879)'),
            ('wilor_exp_a_1v', '(b) WiLoR Exp-A 1v 骨架 (完整 GPU 模式, N=879)'),
        ]
        x = np.arange(len(cats))
        w = 0.37
        for ax, (bkey, title) in zip(axes, panel_specs):
            bd = fair_m['backends'][bkey]
            r_t = bd['target_4cls']['rule']
            g_t = bd['target_4cls']['gcn_v3_deploy']
            r_o = bd['real_other_ood']['rule']
            g_o = bd['real_other_ood']['gcn_v3_deploy']
            r_5 = bd['overall_5cls']['rule']['acc'] * 100.0
            g_5 = bd['overall_5cls']['gcn_v3_deploy']['acc'] * 100.0

            rule_vals = [r_5] + [r_t['per_class_detected_acc'][k] * 100.0 for k in keys] + [r_o['rejection_rate'] * 100.0]
            gcn_vals = [g_5] + [g_t['per_class_detected_acc'][k] * 100.0 for k in keys] + [g_o['rejection_rate'] * 100.0]

            b1 = ax.bar(x - w / 2, rule_vals, w, color=C_SLATE, label='原版几何规则 (15 行)')
            b2 = ax.bar(x + w / 2, gcn_vals, w, color=C_BLUE, label=f'Hand-GCN v3 (5类, 阈值 {fair_m.get("min_conf", 0.55):.2f})')
            ax.axhline(60, color=C_CORAL, linestyle='--', linewidth=1.3, label='题目达标线 (60%)')
            ax.set_ylim(0, 118)
            ax.set_xticks(x)
            ax.set_xticklabels(cats, fontsize=9.6)
            ax.set_title(title, fontsize=11.5, fontweight='bold', pad=10)
            for rect, v in zip(b1, rule_vals):
                ax.text(rect.get_x() + rect.get_width() / 2, v + 1.3, f'{v:.1f}%', ha='center', va='bottom', fontsize=8.0, color='#475569')
            for rect, v, o in zip(b2, gcn_vals, rule_vals):
                diff = v - o
                sign = '+' if diff >= 0 else ''
                ax.text(rect.get_x() + rect.get_width() / 2, v + 1.3, f'{v:.1f}%\n({sign}{diff:.1f})', ha='center', va='bottom', fontsize=8.0, fontweight='bold', color=C_NAVY)

        axes[0].set_ylabel('准确率 / 拒识率 (%)', fontsize=11.5)
        axes[0].legend(loc='lower left', frameon=True, fontsize=8.6)
        axes[1].legend(loc='lower left', frameon=True, fontsize=8.6)
        fig.suptitle(
            f'Hand-GCN v3 同口径评测（官方 bbox IoU 清洗 + user_id 划分测试集，共 {n_tot} 张 = 目标 {n_tgt} + 真实 Other {n_oth}）',
            fontsize=13.0, fontweight='bold', y=1.01,
        )
        fig.tight_layout()
        fig.savefig(CHARTS / 'fig1_gesture_comparison.png')
        plt.close(fig)
        return True

    if fair_m and 'backends' in fair_m:
        cats = ['总体\n(检出)', 'OK', 'Rock\n(石头)', 'Paper\n(布)', 'Scissors\n(剪刀)']
        keys = ['OK', 'Rock', 'Paper', 'Scissors']
        n_det = fair_m.get('detected', 664)
        n_tot = fair_m.get('total_test', 729)
        n_miss = fair_m.get('missing', 65)

        fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.5), sharey=True)
        panel_specs = [
            ('mediapipe', f'(a) MediaPipe 骨架 (低算力轻量模式, N={n_det})'),
            ('wilor_5v', f'(b) WiLoR-5v 骨架 (GPU 高精度模式, N={n_det})'),
        ]
        x = np.arange(len(cats))
        w = 0.36
        for ax, (bkey, title) in zip(axes, panel_specs):
            methods = fair_m['backends'][bkey]['methods']
            r_m = methods['rule']
            g_m = methods['gcn_deploy']
            rule_vals = [r_m['detected_only_acc'] * 100.0] + [r_m['per_class_detected_acc'][k] * 100.0 for k in keys]
            gcn_vals = [g_m['detected_only_acc'] * 100.0] + [g_m['per_class_detected_acc'][k] * 100.0 for k in keys]

            b1 = ax.bar(x - w / 2, rule_vals, w, color=C_SLATE, label='原版几何规则 (15 行)')
            b2 = ax.bar(x + w / 2, gcn_vals, w, color=C_BLUE, label=f'Hand-GCN v2 (部署阈值 {fair_m.get("min_conf", 0.55):.2f})')
            ax.axhline(60, color=C_CORAL, linestyle='--', linewidth=1.3, label='题目达标线 (60%)')
            ax.set_ylim(0, 116)
            ax.set_xticks(x)
            ax.set_xticklabels(cats, fontsize=10)
            ax.set_title(title, fontsize=11.5, fontweight='bold', pad=10)
            for rect, v in zip(b1, rule_vals):
                ax.text(rect.get_x() + rect.get_width() / 2, v + 1.3, f'{v:.1f}%', ha='center', va='bottom', fontsize=8.5, color='#475569')
            for rect, v, o in zip(b2, gcn_vals, rule_vals):
                diff = v - o
                sign = '+' if diff >= 0 else ''
                ax.text(rect.get_x() + rect.get_width() / 2, v + 1.3, f'{v:.1f}%\n({sign}{diff:.1f})', ha='center', va='bottom', fontsize=8.5, fontweight='bold', color=C_NAVY)

        axes[0].set_ylabel('准确率 (%)', fontsize=11.5)
        axes[0].legend(loc='lower right', frameon=True, fontsize=8.8)
        axes[1].legend(loc='lower right', frameon=True, fontsize=8.8)
        fig.suptitle(
            f'手势识别同口径对比（按 user_id 划分同一测试集，共 {n_tot} 张含 {n_miss} 张漏检未计入）',
            fontsize=13.5, fontweight='bold', y=1.01,
        )
        fig.tight_layout()
        fig.savefig(CHARTS / 'fig1_gesture_comparison.png')
        plt.close(fig)
        return True

    if not base_m or not gcn_m:
        return False
    cats = ['总体准确率', 'OK', 'Rock\n(石头)', 'Paper\n(布)', 'Scissors\n(剪刀)']
    keys = ['OK', 'Rock', 'Paper', 'Scissors']

    def rule_acc(k: str) -> float:
        d = base_m.get(k, {})
        tot = sum(d.values())
        return (d.get(k, 0) / tot * 100.0) if tot else 0.0

    old_vals = [base_m['accuracy'] * 100.0] + [rule_acc(k) for k in keys]
    new_vals = [gcn_m['test_acc'] * 100.0] + [gcn_m['per_class_acc'][k] * 100.0 for k in keys]

    x = np.arange(len(cats))
    w = 0.36
    fig, ax = plt.subplots(figsize=(9.6, 5.4))
    b1 = ax.bar(x - w / 2, old_vals, w, color=C_SLATE, label='原版几何规则 (MediaPipe, 100 张)')
    b2 = ax.bar(x + w / 2, new_vals, w, color=C_BLUE, label='新训 Hand-GCN (按受试者划分)')

    ax.axhline(60, color=C_CORAL, linestyle='--', linewidth=1.3, label='题目达标线 (60%)')
    ax.set_ylim(0, 114)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=11)
    ax.set_ylabel('准确率 (%)', fontsize=12)
    ax.set_title('手势识别准确率对比：几何规则 vs 轻量级 Hand-GCN', fontsize=14, fontweight='bold', pad=14)
    ax.legend(loc='lower right', frameon=True, fontsize=9.5)

    for rect, v in zip(b1, old_vals):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 1.4, f'{v:.1f}%', ha='center', va='bottom', fontsize=9, color='#475569')
    for rect, v, o in zip(b2, new_vals, old_vals):
        diff = v - o
        ax.text(rect.get_x() + rect.get_width() / 2, v + 1.4, f'{v:.1f}%\n(+{diff:.1f})', ha='center', va='bottom', fontsize=9, fontweight='bold', color=C_NAVY)

    fig.savefig(CHARTS / 'fig1_gesture_comparison.png')
    plt.close(fig)
    return True


def plot_fig2_confusion_matrix(gcn_m: dict | None) -> bool:
    if not gcn_m or 'confusion_matrix' not in gcn_m:
        return False
    cm = np.array(gcn_m['confusion_matrix'], dtype=np.int64)
    label_map = {
        'OK': 'OK',
        'Rock': 'Rock (石头)',
        'Paper': 'Paper (布)',
        'Scissors': 'Scissors (剪刀)',
        'Other': 'Other (负类)',
    }
    raw_classes = gcn_m.get('classes', ['OK', 'Rock', 'Paper', 'Scissors'])
    classes = [label_map.get(c, c) for c in raw_classes]
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_pct = cm / row_sums * 100.0

    fig, ax = plt.subplots(figsize=(7.6 if len(classes) == 5 else 6.8, 6.2 if len(classes) == 5 else 5.8))
    im = ax.imshow(cm_pct, cmap='Blues', vmin=0, vmax=100)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('行归一化比例 (%)', fontsize=10)

    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, fontsize=9.5)
    ax.set_yticklabels(classes, fontsize=9.5)
    ax.set_xlabel('预测类别', fontsize=11.5)
    ax.set_ylabel('真实类别', fontsize=11.5)
    ver = gcn_m.get('version', 'v2')
    per_src = gcn_m.get('per_source_acc', {})
    src_note = f'双源合并 {int(cm.sum())//2}×2={int(cm.sum())}' if len(per_src) == 2 else f'N={int(cm.sum())}'
    ax.set_title(
        f'Hand-GCN {ver} 测试集混淆矩阵 ({src_note}, argmax {gcn_m["test_acc"]*100:.2f}%)',
        fontsize=12.2, fontweight='bold', pad=12,
    )
    ax.grid(False)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            pct = cm_pct[i, j]
            txt_color = 'white' if pct >= 55 else '#1E293B'
            ax.text(j, i, f'{val}\n({pct:.1f}%)', ha='center', va='center', fontsize=10.5, fontweight='bold' if i == j else 'normal', color=txt_color)

    fig.savefig(CHARTS / 'fig2_confusion_matrix.png')
    plt.close(fig)
    return True


def plot_fig3_gcn_curve(gcn_hist: list[dict]) -> bool:
    if len(gcn_hist) < 2:
        return False
    eps = [r['epoch'] for r in gcn_hist]
    loss = [r['train_loss'] for r in gcn_hist]
    acc = [r['val_acc'] * 100.0 for r in gcn_hist]

    fig, ax1 = plt.subplots(figsize=(8.8, 4.8))
    ax2 = ax1.twinx()

    l1 = ax1.plot(eps, loss, color=C_CORAL, marker='o', linewidth=2.2, markersize=5, label='训练 Loss (CrossEntropy)')
    l2 = ax2.plot(eps, acc, color=C_TEAL, marker='s', linewidth=2.2, markersize=5, label='验证集准确率 (%)')
    best_pt = max(gcn_hist, key=lambda r: r['val_acc'])
    ax2.annotate(
        f'最佳验证 {best_pt["val_acc"]*100:.2f}% (Ep {best_pt["epoch"]})',
        xy=(best_pt['epoch'], best_pt['val_acc'] * 100.0),
        xytext=(best_pt['epoch'] + 4, min(99.5, best_pt['val_acc'] * 100.0 - 5.5)),
        arrowprops=dict(arrowstyle='->', color=C_NAVY, lw=1.2),
        fontsize=9.5, fontweight='bold', color=C_NAVY,
    )

    ax1.set_xlabel('训练轮数 (Epoch)', fontsize=11.5)
    ax1.set_ylabel('训练 Loss', fontsize=11.5, color=C_CORAL)
    ax2.set_ylabel('验证集准确率 (%)', fontsize=11.5, color=C_TEAL)
    ax1.set_title('Hand-GCN 训练收敛曲线（80 Epochs）', fontsize=13.5, fontweight='bold', pad=12)
    ax2.set_ylim(75, 102)
    ax2.grid(False)

    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    ax1.legend(lines, labels, loc='center right', frameon=True, fontsize=9.5)

    fig.savefig(CHARTS / 'fig3_gcn_training_curve.png')
    plt.close(fig)
    return True


def plot_fig4_wilor_curves(wilor_hist: dict[str, dict]) -> bool:
    active = {k: v for k, v in wilor_hist.items() if v.get('epochs')}
    if not active:
        return False
    colors = [C_BLUE, C_AMBER, C_TEAL]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.8))

    for (name, data), col in zip(active.items(), colors):
        eps = [r['epoch'] for r in data['epochs']]
        losses = [r['loss'] for r in data['epochs']]
        vals = [r['val_mpjpe_mm'] for r in data['epochs']]
        ax1.plot(eps, losses, marker='o', linewidth=2.0, markersize=4.5, color=col, label=name)
        if data.get('epoch0_val_mpjpe_mm') is not None:
            ax2.plot([0] + eps, [data['epoch0_val_mpjpe_mm']] + vals, marker='s', linewidth=2.0, markersize=4.5, color=col, label=name)
        else:
            ax2.plot(eps, vals, marker='s', linewidth=2.0, markersize=4.5, color=col, label=name)

    ax1.set_title('WiLoR 单视角训练 Loss 曲线', fontsize=12.5, fontweight='bold')
    ax1.set_xlabel('Epoch', fontsize=11)
    ax1.set_ylabel('总训练 Loss', fontsize=11)
    ax1.legend(frameon=True, fontsize=9)

    ax2.set_title('内部验证集 MPJPE 变化（越低越好）', fontsize=12.5, fontweight='bold')
    ax2.set_xlabel('Epoch (0=预训练起点)', fontsize=11)
    ax2.set_ylabel('MPJPE (mm)', fontsize=11)
    ax2.legend(frameon=True, fontsize=9)

    fig.suptitle('WiLoR-mini 消融实验训练过程记录', fontsize=14, fontweight='bold', y=1.02)
    fig.savefig(CHARTS / 'fig4_wilor_training_curves.png')
    plt.close(fig)
    return True


def _load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding='utf-8'))


def plot_fig5_ablation_mpjpe(base_m: dict | None, evals: list[tuple[str, dict, str]]) -> bool:
    labels, vals, cols, sub = [], [], [], []
    if base_m and base_m.get('wrist_relative_mpjpe_mm') is not None:
        labels.append('MediaPipe\n(轻量基线, 39图)')
        vals.append(base_m['wrist_relative_mpjpe_mm'])
        cols.append(C_SLATE)
        sub.append('')

    for name, d, col in evals:
        labels.append(name)
        vals.append(d['wrist_relative_mpjpe_mm'])
        cols.append(col)
        f3 = d.get('frame_3_mm')
        sub.append(f'3号图: {f3:.1f}mm' if f3 is not None else '')

    if not vals:
        return False

    fig, ax = plt.subplots(figsize=(9.8, 5.4))
    x = np.arange(len(labels))
    bars = ax.bar(x, vals, width=0.55, color=cols)
    ax.axhline(12.0, color=C_CORAL, linestyle='--', linewidth=1.6, label='题目达标线 (< 12.0 mm)')

    ymax = max(vals) * 1.22
    ax.set_ylim(0, ymax)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.8)
    ax.set_ylabel('腕部相对 MPJPE (mm，越低越好)', fontsize=11.5)
    ax.set_title('3D 手部姿态估计全量评测与消融对比 (FreiHAND)', fontsize=13.5, fontweight='bold', pad=14)
    ax.legend(loc='upper right', frameon=True, fontsize=10)

    for rect, v, s in zip(bars, vals, sub):
        txt = f'{v:.2f} mm' + (f'\n{s}' if s else '')
        ax.text(rect.get_x() + rect.get_width() / 2, v + ymax * 0.02, txt, ha='center', va='bottom', fontsize=8.8, fontweight='bold', color=C_NAVY)

    fig.savefig(CHARTS / 'fig5_ablation_mpjpe.png')
    plt.close(fig)
    return True


def plot_fig6_pareto(evals: list[tuple[str, dict, str]], rob_m: dict | None = None) -> bool:
    if len(evals) < 2:
        return False
    gpu_timing = (rob_m or {}).get('pure_gpu_timing')
    timing_map = {}
    std_map = {}
    if gpu_timing:
        timing_map = {
            'baseline_1v.json': gpu_timing['baseline_1v']['gpu_fps_median'],
            'baseline_5v.json': gpu_timing['baseline_5v']['gpu_fps_median'],
            'exp_a_1v.json': gpu_timing['exp_a_1v']['gpu_fps_median'],
        }
        std_map = {
            'baseline_1v.json': gpu_timing['baseline_1v']['gpu_fps_std'],
            'baseline_5v.json': gpu_timing['baseline_5v']['gpu_fps_std'],
            'exp_a_1v.json': gpu_timing['exp_a_1v']['gpu_fps_std'],
        }

    fig, ax = plt.subplots(figsize=(9.0, 5.4))
    used_pure_gpu = False
    label_offsets = {
        'baseline_1v.json': (0, -32),
        'exp_a_1v.json': (0, 15),
        'baseline_5v.json': (16, 15),
    }
    for name, d, col in evals:
        src_key = d.get('_source_file', '')
        xerr = None
        if src_key in timing_map:
            fps = timing_map[src_key]
            xerr = std_map.get(src_key)
            used_pure_gpu = True
        else:
            fps = d['fps']
        err = d['wrist_relative_mpjpe_mm']
        clean = name.replace('\n', ' ')
        if xerr is not None and xerr > 0:
            ax.errorbar(
                fps, err, xerr=xerr, fmt='none', ecolor=col, alpha=0.45,
                elinewidth=2.0, capsize=4, zorder=3,
            )
        ax.scatter(fps, err, s=220, color=col, edgecolors='white', linewidths=2.0, zorder=4)
        off = label_offsets.get(src_key, (0, 12)) if used_pure_gpu else (0, 12)
        fps_txt = f'{fps:.1f}±{xerr:.1f} FPS' if (used_pure_gpu and xerr is not None) else f'{fps:.1f} FPS'
        ax.annotate(
            f'{clean}\n({fps_txt}, {err:.2f} mm)',
            xy=(fps, err), xytext=off, textcoords='offset points',
            ha='center', fontsize=8.8, fontweight='bold', color=C_NAVY,
        )
    ax.axhline(12.0, color=C_CORAL, linestyle='--', linewidth=1.3, label='精度达标线 (12 mm)')
    ax.invert_yaxis()  # 越靠右上角 = 越快且越准！
    if used_pure_gpu:
        gpu_label = rob_m.get('gpu_name', 'RTX 4060')
        ax.set_xlabel(f'纯 GPU 前向推理速度 FPS（{gpu_label} CUDA Event 实测，含 ±std 波动 →）', fontsize=10.5)
        ax.set_title('速度 vs 精度权衡图（FreiHAND 3,960 精度；纯 GPU 测速消除 I/O 抖动）', fontsize=12.6, fontweight='bold', pad=14)
        fig.text(
            0.5, -0.02,
            '注：Exp-A 合并 LoRA 后与原版 1v 网络结构完全同构（零额外推理开销）；1v 两组速度差异落在笔记本 GPU 睿频波动范围内，旧日志 42.1 vs 38.0 源于 I/O/SVD 抖动。',
            ha='center', fontsize=8.2, color='#475569',
        )
    else:
        ax.set_xlabel('推理速度 FPS（越高越快 →）', fontsize=11.5)
        ax.set_title('速度 vs 精度权衡图（右上角最优，FreiHAND 3,960 张）', fontsize=13.5, fontweight='bold', pad=14)
    ax.set_ylabel('腕部相对 MPJPE (mm，越往上越准 ↑)', fontsize=11.5)
    ax.legend(loc='lower left', frameon=True, fontsize=9.5)
    ax.margins(x=0.25, y=0.26)

    fig.savefig(CHARTS / 'fig6_speed_accuracy_pareto.png')
    plt.close(fig)
    return True


def write_summary_md(
    base_m: dict | None,
    gcn_m: dict | None,
    evals: list[tuple[str, dict, str]],
    wilor_hist: dict[str, dict],
    generated: list[str],
    fair_m: dict | None = None,
    rob_m: dict | None = None,
) -> None:
    lines = ['# 答辩 PPT 实验结果汇总', '']
    lines.append('## 1. 手势识别同口径对比')
    if fair_m and fair_m.get('model_version') == 'v3' and 'backends' in fair_m:
        lines.append(
            f'统一测试集（`Hand-GCN v3`）：HaGRID 官方 bbox IoU 清洗 + 按 `user_id` 划分 **{fair_m["total_test"]} 张独立测试样本**'
            f'（目标 4 类 **{fair_m["total_target"]}** + 真实 `Other` 负类 **{fair_m["total_other"]}**；`test` 严格仅整图检测）。'
        )
        lines.append('')
        lines.append('| 骨架后端 | 方法 | 5类总体 (N=879) | 目标4类检出 (N=663) | 目标4类端到端 (N=729) | OK | Rock | Paper | Scissors | 真实 Other 拒识 (N=216) |')
        lines.append('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|')
        for bkey, blabel in [('mediapipe', 'MediaPipe'), ('wilor_exp_a_1v', 'WiLoR Exp-A 1v')]:
            bd = fair_m['backends'][bkey]
            for mkey, mlabel in [('rule', '几何规则 (15 行)'), ('gcn_v3_deploy', f'Hand-GCN v3 (部署 {fair_m["min_conf"]:.2f})')]:
                t4 = bd['target_4cls'][mkey]
                pc = t4['per_class_detected_acc']
                od = bd['real_other_ood'][mkey]
                o5 = bd['overall_5cls'][mkey]['acc']
                lines.append(
                    f'| {blabel} | {mlabel} | **{o5*100:.2f}%** | {t4["detected_only_acc"]*100:.2f}% | {t4["end_to_end_acc"]*100:.2f}% | '
                    f'{pc["OK"]*100:.1f}% | {pc["Rock"]*100:.1f}% | {pc["Paper"]*100:.1f}% | {pc["Scissors"]*100:.1f}% | '
                    f'**{od["rejection_rate"]*100:.2f}%** ({od["rejected_count"]}/{od["detected"]}) |'
                )
    elif fair_m and 'backends' in fair_m:
        n_tot = fair_m['total_test']
        n_det = fair_m['detected']
        n_miss = fair_m['missing']
        lines.append(f'统一测试集：HaGRID 按 `user_id` 划分的 **{n_tot} 张独立图像**（检出 **{n_det}** 张，漏检 **{n_miss}** 张 / `{fair_m["missing_rate"]*100:.2f}%`）。')
        lines.append('')
        lines.append('| 骨架后端 | 方法 | 检出集准确率 (N=664) | 端到端准确率 (N=729) | OK | Rock | Paper | Scissors | 拒识 Other |')
        lines.append('|---|---|---:|---:|---:|---:|---:|---:|---:|')
        for bkey, blabel in [('mediapipe', 'MediaPipe'), ('wilor_5v', 'WiLoR-5v')]:
            methods = fair_m['backends'][bkey]['methods']
            for mkey, mlabel in [
                ('rule', '几何规则 (15 行)'),
                ('gcn_argmax', 'Hand-GCN v2 (argmax)'),
                ('gcn_deploy', f'Hand-GCN v2 (部署 {fair_m["min_conf"]:.2f})'),
            ]:
                md = methods[mkey]
                pc = md['per_class_detected_acc']
                lines.append(
                    f'| {blabel} | {mlabel} | {md["detected_only_acc"]*100:.2f}% | {md["end_to_end_acc"]*100:.2f}% | '
                    f'{pc["OK"]*100:.1f}% | {pc["Rock"]*100:.1f}% | {pc["Paper"]*100:.1f}% | {pc["Scissors"]*100:.1f}% | {md["other_rejected_count"]} |'
                )
    else:
        lines.append('| 方案 | 总体准确率 | OK | Rock (石头) | Paper (布) | Scissors (剪刀) | 测试样本 |')
        lines.append('|---|---:|---:|---:|---:|---:|---|')
        if base_m:
            def ra(k):
                d = base_m.get(k, {})
                return f'{d.get(k,0)/max(1,sum(d.values()))*100:.1f}%'
            lines.append(f'| 原版几何规则 (MediaPipe) | {base_m["accuracy"]*100:.2f}% | {ra("OK")} | {ra("Rock")} | {ra("Paper")} | {ra("Scissors")} | HaGRID 100 张 |')
        if gcn_m:
            pc = gcn_m['per_class_acc']
            lines.append(f'| **新训 Hand-GCN** | **{gcn_m["test_acc"]*100:.2f}%** | **{pc["OK"]*100:.2f}%** | **{pc["Rock"]*100:.2f}%** | **{pc["Paper"]*100:.2f}%** | **{pc["Scissors"]*100:.2f}%** | 双源合并 {gcn_m["test_samples"]} 条 |')

    lines += ['', '## 2. 3D 姿态估计全量评测与消融对比（FreiHAND）']
    lines.append('| 实验组 | 样本数 | 腕部相对 MPJPE (mm) | 诊断 PA-MPJPE (mm) | P95 / P99 (mm) | PCK@20mm | 3号图 (mm) | 端到端 FPS (3090 含I/O) |')
    lines.append('|---|---:|---:|---:|---:|---:|---:|---:|')
    if base_m and base_m.get('wrist_relative_mpjpe_mm') is not None:
        lines.append(f'| MediaPipe 轻量基线 | {base_m.get("detected",39)}/{base_m.get("images",40)} | {base_m["wrist_relative_mpjpe_mm"]:.2f} | {base_m.get("diagnostic_pa_mpjpe_mm",0):.2f} | — | — | — | — |')
    for name, d, _ in evals:
        clean = name.replace('\n', ' ')
        f3 = f'{d["frame_3_mm"]:.2f}' if d.get('frame_3_mm') is not None else '—'
        lines.append(
            f'| {clean} | {d["count"]} | **{d["wrist_relative_mpjpe_mm"]:.2f}** | {d["pa_mpjpe_mm"]:.2f} | '
            f'{d["p95_mm"]:.2f} / {d["p99_mm"]:.2f} | {d["pck_20mm"]*100:.2f}% | {f3} | {d["fps"]:.2f} |'
        )

    if rob_m and 'pure_gpu_timing' in rob_m:
        gt_map = rob_m['pure_gpu_timing']
        lines += ['', f'### 纯 GPU 前向推理测速（{rob_m.get("gpu_name", "GPU")}，CUDA Event，不含 I/O）']
        lines.append('| 模型配置 | 中位耗时 (ms) | 中位 FPS | 标准差 | 说明 |')
        lines.append('|---|---:|---:|---:|---|')
        for key, label, note in [
            ('baseline_1v', 'WiLoR 原版 (1v)', '基准'),
            ('exp_a_1v', 'Exp-A LoRA (1v)', 'merge 后同构，零额外开销'),
            ('baseline_5v', 'WiLoR 原版 (5v TTA)', '5 视角计算量 ×5'),
        ]:
            t = gt_map[key]
            lines.append(f'| {label} | {t["gpu_ms_median"]:.2f} | **{t["gpu_fps_median"]:.2f}** | ±{t["gpu_fps_std"]:.2f} | {note} |')

    if rob_m and 'robustness_stress_test' in rob_m:
        rst = rob_m['robustness_stress_test']
        lines += ['', f'### Exp-A 抗遗忘与裁框扰动压力测试（FreiHAND eval 前 {rob_m["subset_count"]} 张，seed={rob_m["seed"]}）']
        lines.append('| 场景 | Baseline 1v MPJPE (mm) | Exp-A 1v MPJPE (mm) | Δ (Exp-A − Base) | Baseline P95 | Exp-A P95 |')
        lines.append('|---|---:|---:|---:|---:|---:|')
        for sc in rst['baseline_1v']:
            b = rst['baseline_1v'][sc]
            a = rst['exp_a_1v'][sc]
            dl = rst['exp_a_minus_baseline'][sc]['mpjpe_delta_mm']
            lines.append(f'| `{sc}` | {b["mpjpe_mm"]:.2f} | {a["mpjpe_mm"]:.2f} | {dl:+.2f} mm | {b["p95_mm"]:.2f} | {a["p95_mm"]:.2f} |')

    if rob_m and 'tta_diagnostic' in rob_m:
        tt = rob_m['tta_diagnostic']
        t3 = tt['baseline_3v_small_angle']
        t5 = tt['baseline_5v_72deg']
        lines += ['', '### TTA 视角策略诊断（原版 WiLoR，前 400 张）']
        lines.append(f'- 小角度 3v `(-15°, 0°, +15°)`：MPJPE `{t3["mpjpe_mm"]:.2f} mm` | P95 `{t3["p95_mm"]:.2f} mm` | 3号图 **`{t3["frame_3_mm"]:.2f} mm`** | `{t3["gpu_fps"]:.2f} FPS`')
        lines.append(f'- 原版 5v `72° 步长`：MPJPE `{t5["mpjpe_mm"]:.2f} mm` | P95 `{t5["p95_mm"]:.2f} mm` | 3号图 **`{t5["frame_3_mm"]:.2f} mm`** | `{t5["gpu_fps"]:.2f} FPS`')

    if any(v.get('epochs') for v in wilor_hist.values()):
        lines += ['', '## 3. WiLoR 逐轮训练摘要（内部验证集）']
        for name, data in wilor_hist.items():
            eps = data.get('epochs', [])
            if not eps:
                continue
            best = min(eps, key=lambda r: r['val_mpjpe_mm'])
            avg_s = float(np.mean([r['elapsed_sec'] for r in eps]))
            lines.append(f'- **{name}**：已完成 {len(eps)}/{eps[0]["total"]} 轮 | 起点 `{data["epoch0_val_mpjpe_mm"]} mm` → 最佳 `{best["val_mpjpe_mm"]:.3f} mm` (Ep {best["epoch"]}) | 均耗时 `{avg_s:.1f}s/轮`')

    lines += ['', '## 4. 已生成的 PPT 图表（300 DPI）']
    for fn in generated:
        lines.append(f'- `reports/charts/{fn}`')

    (REPORTS / 'ppt_summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    setup_style()
    REPORTS.mkdir(parents=True, exist_ok=True)
    CHARTS.mkdir(parents=True, exist_ok=True)

    base_m = _load_json(ROOT / 'metrics.json')
    gcn_m = _load_json(WEIGHTS / 'gesture_metrics.json')
    fair_m = _load_json(REPORTS / 'gesture_fair_eval.json')
    rob_m = _load_json(REPORTS / 'wilor_robustness.json')
    if (LOGS / 'train_gcn_v3.log').exists():
        gcn_log = LOGS / 'train_gcn_v3.log'
    elif (LOGS / 'train_gcn_v2.log').exists():
        gcn_log = LOGS / 'train_gcn_v2.log'
    else:
        gcn_log = LOGS / 'train_stage14.log'
    gcn_hist = parse_gcn_log(gcn_log)
    wilor_hist = parse_wilor_log(LOGS / 'train_stage56.log')

    eval_specs = [
        ('WiLoR 原版\n(1 视角)', REPORTS / 'baseline_1v.json', C_BLUE),
        ('WiLoR 原版\n(5 视角 TTA)', REPORTS / 'baseline_5v.json', C_PURPLE),
        ('Exp-A\n(LoRA 微调, 1v)', REPORTS / 'exp_a_1v.json', '#3B82F6'),
        ('Exp-B\n(+增强/骨长, 1v)', REPORTS / 'exp_b_1v.json', C_AMBER),
        ('Exp-C\n(+5视角蒸馏, 1v)', REPORTS / 'exp_c_student_1v.json', C_TEAL),
    ]
    evals = []
    for label, path, col in eval_specs:
        d = _load_json(path)
        if d is not None:
            d['_source_file'] = path.name
            evals.append((label, d, col))

    history = {
        'hand_gcn_epochs': gcn_hist,
        'wilor_runs': wilor_hist,
    }
    (REPORTS / 'training_history.json').write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding='utf-8')

    generated = []
    if plot_fig1_gesture_comparison(base_m, gcn_m, fair_m):
        generated.append('fig1_gesture_comparison.png')
    if plot_fig2_confusion_matrix(gcn_m):
        generated.append('fig2_confusion_matrix.png')
    if plot_fig3_gcn_curve(gcn_hist):
        generated.append('fig3_gcn_training_curve.png')
    if plot_fig4_wilor_curves(wilor_hist):
        generated.append('fig4_wilor_training_curves.png')
    if plot_fig5_ablation_mpjpe(base_m, evals):
        generated.append('fig5_ablation_mpjpe.png')
    if plot_fig6_pareto(evals, rob_m):
        generated.append('fig6_speed_accuracy_pareto.png')

    write_summary_md(base_m, gcn_m, evals, wilor_hist, generated, fair_m, rob_m)
    print(f'已生成 {len(generated)} 张高清 PPT 图表到 {CHARTS}:')
    for fn in generated:
        print('  -', fn)
    print(f'已生成数据汇总: {REPORTS / "ppt_summary.md"}')
    print(f'已生成逐轮记录: {REPORTS / "training_history.json"}')


if __name__ == '__main__':
    main()
