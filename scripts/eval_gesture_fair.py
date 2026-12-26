"""Hand-GCN v3 完整同口径评测脚本（含 4 类目标 + 真实 Other OOD + 旧 v2 集对照 + 6 角度 SO(3) 验证）。

输出 reports/gesture_fair_eval.json，涵盖：
1. Primary v3 Benchmark（data/hagrid_v3/，官方 bbox IoU 清洗 + 按 user_id 划分 test 集）：
   - 分别评测 mediapipe 与 wilor_exp_a_1v 两个后端（绝不把同一批图像混算双倍样本）
   - 4 类目标手势：检出集准确率、端到端准确率（含漏检）、各类准确率、误拒识 Other 数
   - 真实 Other OOD 负类集（9 类非重叠手势 + no_gesture 第二只手）：真拒识率与分源拒识率
   - 5 类整体准确率与 5×5 混淆矩阵
   - FP -> OK 假阳性错误数与占比（对比 v2 的 63.8%）
2. Legacy v2 Test-Set Reference（在旧未清洗 data/hagrid_4cls/skeletons_3d*.npz 上复测 v3 权重）
3. 6 角度 3D 旋转不变性验证（0° / +45°Z / +90°Z / +45°X / +45°Y / 180°Y）
4. 5 种合成 OOD 手势拒识测试（Pointing / Three / ThumbsUp / PinkyOnly / RockOn）
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hand import gesture
from models.hand_gcn import GESTURE_CLASSES, TARGET_CLASSES, GestureClassifier


def _so3_rotation_matrix(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    rx, ry, rz = np.deg2rad([rx_deg, ry_deg, rz_deg])
    Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]], dtype=np.float32)
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]], dtype=np.float32)
    Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]], dtype=np.float32)
    return (Rz @ Ry @ Rx).astype(np.float32)


def _synth_pose(ext: list[float]) -> np.ndarray:
    p = np.zeros((21, 3), dtype=np.float32)
    bases = {
        1: np.array([-0.35, -0.25, 0.0], dtype=np.float32),
        5: np.array([-0.32, -0.95, 0.0], dtype=np.float32),
        9: np.array([0.00, -1.00, 0.0], dtype=np.float32),
        13: np.array([0.30, -0.92, 0.0], dtype=np.float32),
        17: np.array([0.55, -0.78, 0.0], dtype=np.float32),
    }
    for s, e in zip((1, 5, 9, 13, 17), ext):
        p[s] = bases[s]
        for k in (1, 2, 3):
            ang = (1.0 - e) * (k * 0.95)
            dx = -0.05 * k if s == 1 else 0.0
            dy = -float(np.cos(ang)) * 0.30
            dz = float(np.sin(ang)) * 0.30
            p[s + k] = p[s + k - 1] + np.array([dx, dy, dz], dtype=np.float32)
    return p


def _eval_4cls_subset(
    preds: list[str],
    labels: np.ndarray,
    total_target_per_class: dict[str, int],
    total_target: int,
) -> dict:
    detected = len(labels)
    correct = 0
    other_rej = 0
    cls_ok = {c: 0 for c in TARGET_CLASSES}
    cls_det = {c: 0 for c in TARGET_CLASSES}
    for pr, y_idx in zip(preds, labels.tolist()):
        gt = TARGET_CLASSES[y_idx]
        cls_det[gt] += 1
        if pr == 'Other':
            other_rej += 1
        if pr == gt:
            correct += 1
            cls_ok[gt] += 1
    return {
        'detected': detected,
        'detected_only_acc': round(correct / max(detected, 1), 4),
        'end_to_end_acc': round(correct / max(total_target, 1), 4),
        'correct_count': correct,
        'other_false_reject_count': other_rej,
        'per_class_detected_acc': {c: round(cls_ok[c] / max(cls_det[c], 1), 4) for c in TARGET_CLASSES},
        'per_class_e2e_acc': {c: round(cls_ok[c] / max(total_target_per_class[c], 1), 4) for c in TARGET_CLASSES},
    }


def _eval_other_ood(preds: list[str], orig_labels: np.ndarray) -> dict:
    total = len(orig_labels)
    rejected = sum(1 for pr in preds if pr == 'Other')
    per_orig_tot: Counter[str] = Counter()
    per_orig_rej: Counter[str] = Counter()
    for pr, ol in zip(preds, orig_labels.tolist()):
        per_orig_tot[str(ol)] += 1
        if pr == 'Other':
            per_orig_rej[str(ol)] += 1
    return {
        'detected': total,
        'rejected_count': rejected,
        'rejection_rate': round(rejected / max(total, 1), 4),
        'per_orig_label': {
            k: {
                'count': int(per_orig_tot[k]),
                'rejected': int(per_orig_rej[k]),
                'rejection_rate': round(per_orig_rej[k] / max(per_orig_tot[k], 1), 4),
            }
            for k in sorted(per_orig_tot.keys())
        },
    }


def _eval_5cls_cm(preds: list[str], labels: np.ndarray) -> tuple[float, list[list[int]]]:
    c2i = {c: i for i, c in enumerate(GESTURE_CLASSES)}
    cm = np.zeros((len(GESTURE_CLASSES), len(GESTURE_CLASSES)), dtype=np.int64)
    for pr, y_idx in zip(preds, labels.tolist()):
        cm[y_idx, c2i.get(pr, 4)] += 1
    tot = int(cm.sum())
    acc = float(np.trace(cm) / tot) if tot > 0 else 0.0
    return round(acc, 4), cm.tolist()


def main() -> None:
    clf = GestureClassifier(ROOT / 'weights')
    print(f'加载分类器 | backend={clf.backend} | classes={clf.classes} | min_conf={clf.min_conf}')

    # ==================== 1. Primary v3 Benchmark ====================
    ann_v3_path = ROOT / 'data' / 'hagrid_v3' / 'annotations_v3.json'
    ann_v3 = json.loads(ann_v3_path.read_text(encoding='utf-8'))
    test_v3 = [r for r in ann_v3 if r['split'] == 'test']
    cls_totals = Counter(r['label'] for r in test_v3)
    total_per_class = {c: int(cls_totals.get(c, 0)) for c in GESTURE_CLASSES}
    total_target_per_class = {c: total_per_class[c] for c in TARGET_CLASSES}
    total_target = sum(total_target_per_class.values())
    total_other = total_per_class['Other']
    total_all = len(test_v3)

    v3_backends_spec = [
        ('mediapipe', ROOT / 'data' / 'hagrid_v3' / 'skeletons_mp_v3.npz'),
        ('wilor_exp_a_1v', ROOT / 'data' / 'hagrid_v3' / 'skeletons_wilor_exp_a_v3.npz'),
    ]

    v3_out: dict[str, dict] = {}
    rot_results: dict[str, dict] = {}

    rot_specs = [
        ('0°', (0, 0, 0)),
        ('+45°Z', (0, 0, 45)),
        ('+90°Z', (0, 0, 90)),
        ('+45°X', (45, 0, 0)),
        ('+45°Y', (0, 45, 0)),
        ('180°Y', (0, 180, 0)),
    ]

    for bname, npz_path in v3_backends_spec:
        d = np.load(str(npz_path), allow_pickle=False)
        te = d['splits'] == 'test'
        jt = d['joints_3d'][te]
        yt = d['labels'][te]
        ot = d['orig_labels'][te]
        ht = d['handedness'][te]

        tgt_mask = yt < 4
        oth_mask = yt == 4

        rule_all = [gesture(j) for j in jt]
        argmax_all = [clf.classes[int(np.argmax(clf.predict_logits(j)))] for j in jt]
        deploy_all = [clf.predict(j)[0] for j in jt]

        def slice_list(lst, mask):
            return [lst[i] for i in range(len(lst)) if mask[i]]

        dep_acc5, dep_cm5 = _eval_5cls_cm(deploy_all, yt)
        arg_acc5, arg_cm5 = _eval_5cls_cm(argmax_all, yt)
        rule_acc5, rule_cm5 = _eval_5cls_cm(rule_all, yt)

        # FP -> OK 诊断（在全部 5 类部署预测上统计）
        dep_errors = sum(1 for pr, y in zip(deploy_all, yt.tolist()) if pr != clf.classes[y])
        dep_fp_ok = sum(1 for pr, y in zip(deploy_all, yt.tolist()) if y != 0 and pr == 'OK')
        arg_errors = sum(1 for pr, y in zip(argmax_all, yt.tolist()) if pr != clf.classes[y])
        arg_fp_ok = sum(1 for pr, y in zip(argmax_all, yt.tolist()) if y != 0 and pr == 'OK')

        # 仅 4 类目标上的 FP -> OK 统计（与 v2 可比）
        arg_4_errors = sum(1 for pr, y in zip(slice_list(argmax_all, tgt_mask), yt[tgt_mask].tolist()) if pr != clf.classes[y])
        arg_4_fp_ok = sum(1 for pr, y in zip(slice_list(argmax_all, tgt_mask), yt[tgt_mask].tolist()) if y != 0 and pr == 'OK')

        v3_out[bname] = {
            'detected_total': int(len(yt)),
            'missing_total': total_all - int(len(yt)),
            'detected_target': int(tgt_mask.sum()),
            'missing_target': total_target - int(tgt_mask.sum()),
            'detected_other': int(oth_mask.sum()),
            'missing_other': total_other - int(oth_mask.sum()),
            'handedness_counts': {k: int(v) for k, v in sorted(Counter(str(x) for x in ht.tolist()).items())},
            'target_4cls': {
                'rule': _eval_4cls_subset(slice_list(rule_all, tgt_mask), yt[tgt_mask], total_target_per_class, total_target),
                'gcn_v3_argmax': _eval_4cls_subset(slice_list(argmax_all, tgt_mask), yt[tgt_mask], total_target_per_class, total_target),
                'gcn_v3_deploy': _eval_4cls_subset(slice_list(deploy_all, tgt_mask), yt[tgt_mask], total_target_per_class, total_target),
            },
            'real_other_ood': {
                'rule': _eval_other_ood(slice_list(rule_all, oth_mask), ot[oth_mask]),
                'gcn_v3_deploy': _eval_other_ood(slice_list(deploy_all, oth_mask), ot[oth_mask]),
            },
            'overall_5cls': {
                'rule': {'acc': rule_acc5, 'confusion_matrix': rule_cm5},
                'gcn_v3_argmax': {'acc': arg_acc5, 'confusion_matrix': arg_cm5},
                'gcn_v3_deploy': {'acc': dep_acc5, 'confusion_matrix': dep_cm5},
            },
            'error_diagnosis': {
                'deploy_5cls_errors': dep_errors,
                'deploy_5cls_fp_into_ok': dep_fp_ok,
                'deploy_5cls_fp_into_ok_share': round(dep_fp_ok / max(dep_errors, 1), 4),
                'argmax_5cls_errors': arg_errors,
                'argmax_5cls_fp_into_ok': arg_fp_ok,
                'argmax_5cls_fp_into_ok_share': round(arg_fp_ok / max(arg_errors, 1), 4),
                'argmax_target4_errors': arg_4_errors,
                'argmax_target4_fp_into_ok': arg_4_fp_ok,
                'argmax_target4_fp_into_ok_share': round(arg_4_fp_ok / max(arg_4_errors, 1), 4),
            },
        }

        # 6 角度 3D 旋转不变性验证（用真实测试样本）
        base_ok = sum(1 for pr, y in zip(deploy_all, yt.tolist()) if pr == clf.classes[y])
        angle_acc = {}
        max_logit_diff = 0.0
        ref_logits = np.stack([clf.predict_logits(j) for j in jt[:200]])
        for aname, (rx, ry, rz) in rot_specs:
            R = _so3_rotation_matrix(rx, ry, rz)
            rot_j = jt @ R.T
            rot_preds = [clf.predict(j)[0] for j in rot_j]
            ok_cnt = sum(1 for pr, y in zip(rot_preds, yt.tolist()) if pr == clf.classes[y])
            angle_acc[aname] = round(ok_cnt / max(len(yt), 1), 4)
            rot_logits = np.stack([clf.predict_logits(j) for j in rot_j[:200]])
            max_logit_diff = max(max_logit_diff, float(np.max(np.abs(ref_logits - rot_logits))))
        rot_results[bname] = {
            'base_deploy_5cls_acc': round(base_ok / max(len(yt), 1), 4),
            'per_angle_5cls_acc': angle_acc,
            'max_logit_diff_200_samples': round(max_logit_diff, 8),
        }

    # ==================== 2. Legacy v2 Test-Set Reference ====================
    legacy_out: dict[str, dict] = {}
    legacy_specs = [
        ('mediapipe_legacy_v2_set', ROOT / 'data' / 'hagrid_4cls' / 'skeletons_3d_mp.npz'),
        ('wilor_5v_legacy_v2_set', ROOT / 'data' / 'hagrid_4cls' / 'skeletons_3d.npz'),
    ]
    for lname, lpath in legacy_specs:
        if not lpath.exists():
            continue
        d = np.load(str(lpath), allow_pickle=False)
        te = d['splits'] == 'test'
        jt, yt = d['joints_3d'][te], d['labels'][te]
        dep_p = [clf.predict(j)[0] for j in jt]
        rule_p = [gesture(j) for j in jt]
        dep_ok = sum(1 for pr, y in zip(dep_p, yt.tolist()) if pr == TARGET_CLASSES[y])
        rule_ok = sum(1 for pr, y in zip(rule_p, yt.tolist()) if pr == TARGET_CLASSES[y])
        legacy_out[lname] = {
            'detected': int(len(yt)),
            'v3_deploy_acc': round(dep_ok / max(len(yt), 1), 4),
            'rule_acc': round(rule_ok / max(len(yt), 1), 4),
            'v3_other_false_reject': sum(1 for pr in dep_p if pr == 'Other'),
        }

    # ==================== 3. Synthetic OOD Rejection ====================
    ood_specs = [
        ('Pointing', [0.1, 1.0, 0.0, 0.0, 0.0]),
        ('Three', [0.1, 1.0, 1.0, 1.0, 0.0]),
        ('ThumbsUp', [1.0, 0.0, 0.0, 0.0, 0.0]),
        ('PinkyOnly', [0.0, 0.0, 0.0, 0.0, 1.0]),
        ('RockOn', [0.1, 1.0, 0.0, 0.0, 1.0]),
    ]
    synth_ood = []
    for oname, ext in ood_specs:
        pose = _synth_pose(ext)
        g_pred, g_conf = clf.predict(pose)
        r_pred = gesture(pose)
        synth_ood.append({
            'pose': oname,
            'gcn_pred': g_pred,
            'gcn_conf': round(float(g_conf), 4),
            'gcn_rejected': g_pred == 'Other',
            'rule_pred': r_pred,
            'rule_rejected': r_pred == 'Other',
        })

    report = {
        'model_version': 'v3',
        'backend_loaded': clf.backend,
        'classes': GESTURE_CLASSES,
        'min_conf': clf.min_conf,
        'dataset': 'HaGRID 5-class v3 (official bbox IoU cleaned + user_id split, test set)',
        'total_test': total_all,
        'total_target': total_target,
        'total_other': total_other,
        'total_per_class': total_per_class,
        'backends': v3_out,
        'so3_rotation_test': rot_results,
        'legacy_v2_test_set_reference': legacy_out,
        'ood_rejection_synthetic': synth_ood,
    }

    out_path = ROOT / 'reports' / 'gesture_fair_eval.json'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'\n已保存 v3 同口径评测报告: {out_path}')
    print(f'测试集独立样本: 总 {total_all} (目标 4 类 {total_target} + 真实 Other 负类 {total_other})')
    for bname, bd in v3_out.items():
        print(f'\n=== [{bname}] (检出 {bd["detected_total"]}/{total_all}, 目标 {bd["detected_target"]}/{total_target}, Other {bd["detected_other"]}/{total_other}) ===')
        for mname in ('rule', 'gcn_v3_argmax', 'gcn_v3_deploy'):
            md = bd['target_4cls'][mname]
            print(f'  目标4类 {mname:14s}: det={md["detected_only_acc"]*100:5.2f}% | e2e={md["end_to_end_acc"]*100:5.2f}% | false_Other={md["other_false_reject_count"]:2d} | {md["per_class_detected_acc"]}')
        for mname in ('rule', 'gcn_v3_deploy'):
            od = bd['real_other_ood'][mname]
            print(f'  真实Other {mname:14s}: 拒识率={od["rejection_rate"]*100:5.2f}% ({od["rejected_count"]}/{od["detected"]})')
        o5 = bd['overall_5cls']
        print(f'  5类整体准确率: rule={o5["rule"]["acc"]*100:5.2f}% | argmax={o5["gcn_v3_argmax"]["acc"]*100:5.2f}% | deploy={o5["gcn_v3_deploy"]["acc"]*100:5.2f}%')
        ed = bd['error_diagnosis']
        print(f'  FP->OK 诊断: 5类部署 {ed["deploy_5cls_fp_into_ok"]}/{ed["deploy_5cls_errors"]} ({ed["deploy_5cls_fp_into_ok_share"]*100:.1f}%) | 4类argmax {ed["argmax_target4_fp_into_ok"]}/{ed["argmax_target4_errors"]} ({ed["argmax_target4_fp_into_ok_share"]*100:.1f}%)')
        rt = rot_results[bname]
        print(f'  SO(3) 6角度: {rt["per_angle_5cls_acc"]} | max_logit_diff={rt["max_logit_diff_200_samples"]:.2e}')
    print('\n旧 v2 未清洗测试集参考:')
    for k, v in legacy_out.items():
        print(f'  {k}: v3_deploy={v["v3_deploy_acc"]*100:.2f}% | rule={v["rule_acc"]*100:.2f}% | false_Other={v["v3_other_false_reject"]}')
    print('\n合成 OOD 拒识:')
    for row in synth_ood:
        print(f'  {row["pose"]:10s}: GCN={row["gcn_pred"]:8s} (conf={row["gcn_conf"]:.3f}) | Rule={row["rule_pred"]}')


if __name__ == '__main__':
    main()
