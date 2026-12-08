"""Build the Chinese HEVA comparison slides from verified results and model settings."""

import csv
import json
from pathlib import Path
from statistics import median

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt


OUT = Path(__file__).resolve().parents[1] / 'cases24/analyze/three_models'
FIGURES = OUT / 'figures'
MODEL_NAMES = {'RF': '随机森林', 'XGB': 'XGBoost', 'LGBM': 'LightGBM'}
MODEL_SHORT = {'RF': 'RF', 'XGB': 'XGBoost', 'LGBM': 'LightGBM'}
INK = '18304B'
TEXT = '263849'
MUTED = '54677B'
LINE = 'DCE4EB'
TEAL = '246E72'
ORANGE = 'A3542E'
FONT = 'Noto Sans CJK SC'


def rows(name):
    with (OUT / f'{name}.csv').open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def color(hexcode):
    return RGBColor.from_string(hexcode)


def typeface(run, size, rgb=TEXT, bold=False):
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.color.rgb = color(rgb)
    run.font.bold = bold
    rpr = run._r.get_or_add_rPr()
    east_asian = OxmlElement('a:ea')
    east_asian.set('typeface', FONT)
    rpr.append(east_asian)


def textbox(slide, message, x, y, width, height, size=16, rgb=TEXT, bold=False, alignment=PP_ALIGN.LEFT):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(width), Inches(height))
    tf = shape.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_left = tf.margin_right = Inches(0)
    tf.margin_top = tf.margin_bottom = Inches(0)
    for i, line in enumerate(message.split('\n')):
        paragraph = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        paragraph.alignment = alignment
        paragraph.space_after = Pt(0)
        paragraph.line_spacing = 1.10
        typeface(paragraph.add_run(), size, rgb, bold)
        paragraph.runs[0].text = line
    return shape


def rule(slide, x, y, width, height=.012, rgb=LINE):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(width), Inches(height))
    shape.fill.solid()
    shape.fill.fore_color.rgb = color(rgb)
    shape.line.fill.background()


def picture(slide, stem, x, y, width, height):
    path = FIGURES / f'{stem}.png'
    with Image.open(path) as image:
        w_px, h_px = image.size
    factor = min(width / w_px, height / h_px)
    w, h = w_px * factor, h_px * factor
    return slide.shapes.add_picture(str(path), Inches(x + (width - w) / 2), Inches(y + (height - h) / 2),
                                    width=Inches(w), height=Inches(h))


def heading(deck, title, subtitle, page):
    slide = deck.slides.add_slide(deck.slide_layouts[6])
    textbox(slide, title, .66, .40, 14.2, .61, size=32, rgb=INK, bold=True)
    textbox(slide, subtitle, .66, 1.08, 14.82, .40, size=16, rgb=MUTED)
    textbox(slide, str(page), 15.13, 8.48, .25, .25, size=10, rgb=MUTED, alignment=PP_ALIGN.RIGHT)
    return slide


def footer(slide, text):
    rule(slide, .66, 8.28, 14.68)
    textbox(slide, text, .66, 8.47, 14.16, .29, size=10.5, rgb=MUTED)


def notes(slide, paragraphs):
    slide.notes_slide.notes_text_frame.text = '\n\n'.join(paragraphs)


def comparison_table(slide, x, y, widths, header, values, emphasis=None, *, step=.43):
    offsets = [x + sum(widths[:i]) for i in range(len(widths))]
    for col, name in enumerate(header):
        halign = PP_ALIGN.LEFT if not col else PP_ALIGN.RIGHT
        textbox(slide, name, offsets[col], y, widths[col] - .045, .28, 11.8, MUTED, True, halign)
    rule(slide, x, y + .34, sum(widths), rgb='CBD7E1')
    for j, record in enumerate(values):
        top = y + .43 + j * step
        is_emphasis = record[0] == emphasis
        for col, text in enumerate(record):
            halign = PP_ALIGN.LEFT if not col else PP_ALIGN.RIGHT
            textbox(slide, text, offsets[col], top, widths[col] - .045, .31, 13, TEAL if is_emphasis else TEXT,
                    is_emphasis, halign)
        rule(slide, x, top + .34, sum(widths))


def slide_one(deck):
    title = '多情景机器学习模型构建'
    slide = heading(deck, title, '上海台风贝碧嘉 · 24 组 WRF–FDDA 配置下的 HEVA 风险重构', 1)
    textbox(slide, '24  ×  6,872  =  164,928', .66, 1.83, 8.04, .68, 37, TEAL, True)
    textbox(slide, '模拟情景  ×  固定网格  =  网格—情景记录', .66, 2.68, 7.97, .34, 15, MUTED)
    rule(slide, .66, 3.25, 7.67)
    textbox(slide, '四维输入', .66, 3.56, 1.52, .36, 17, INK, True)
    textbox(slide, '危险性 H、暴露度 E、脆弱性 V、适应能力 A', 2.37, 3.58, 5.72, .34, 15.5)
    textbox(slide, '18 指标输入', .66, 4.20, 1.52, .36, 17, INK, True)
    textbox(slide, '6 项动态风雨指标与 12 项静态指标', 2.37, 4.22, 5.72, .37, 15.5)
    textbox(slide, '训练模型', .66, 4.84, 1.52, .36, 17, INK, True)
    textbox(slide, '随机森林、XGBoost、LightGBM', 2.37, 4.86, 5.72, .36, 15.5)
    textbox(slide, '共同输出', .66, 5.48, 1.52, .36, 17, INK, True)
    textbox(slide, 'HEVA 原始风险', 2.37, 5.50, 4.83, .34, 15.5)
    textbox(slide, 'R = H × E × V / max(A, 10⁻⁶)', 2.37, 6.02, 5.72, .52, 20.5, ORANGE, True)
    rule(slide, 8.66, 1.85, .012, 5.55)
    textbox(slide, '空间分块五折', 9.05, 1.82, 6.18, .38, 19, INK, True)
    picture(slide, 'spatial_folds', 9.13, 2.29, 5.95, 4.77)
    textbox(slide, '107 个 10 × 10 网格块，同一网格的 24 个情景始终同折。',
            9.05, 7.14, 6.2, .62, 14, TEXT)
    footer(slide, '数据依据  24 情景固定 HEVA 源数据与原 XGBoost 空间折分配')
    note = [
        '24 组配置来自贝碧嘉同一历史台风。每组包含相同的 6,872 个 D03 有效网格。四维和 18 指标使用同一个冻结归一化尺度。归一化后的 18 指标包括 6 项随 WRF 配置变化的风雨指标，以及 12 项固定社会经济、环境和适应能力指标。',
        '以原始 HEVA 风险 R_raw 为目标。仅把 HEVA 四维值或 18 项归一化指标作为预测特征。情景编号、网格 ID、坐标、区划、折号、风险标签和其他风险派生字段均排除。',
        '空间分组沿用原 XGBoost 的 GroupKFold(5)。每次用其余四折学习，给保留折生成折外预测（out-of-fold, OOF）和 TreeSHAP。四维输入另做五格间距缓冲，剔除与测试格距离 ≤5 格的训练格。',
        'LightGBM 使用 L2 损失、600 轮、最大树深 4、学习率 0.03、每轮 80% 行抽样与 80% 特征抽样。随机森林沿用原有 600 棵树配置。固定参数评估，使用相同测试记录。',
    ]
    notes(slide, note)
    return title, [
        '24 组 WRF–FDDA 配置 × 6,872 个固定网格，共 164,928 条网格—情景记录。',
        '并行比较 HEVA 四维输入与 18 个归一化指标。共同目标为原始风险 R = H × E × V / max(A, 10⁻⁶)。',
        '沿用原 XGBoost 的 107 个空间块及五折分配。同一网格的全部情景同折。',
    ], note


def slide_parameters(deck):
    title = '三种模型的参数选择与训练'
    slide = heading(deck, title, '从存档确认模型参数，固定设置后用同一空间五折评估。', 2)
    release = OUT.parents[1]
    rf, xgb, lgbm = [json.loads((release / filename).read_text())['params'] for filename in (
        'RandomForest/pooled_RF_dimension_raw/fold1.json',
        'XGBoost/pooled_XGB_dimension_raw/fingerprint.json',
        'LightGBM/pooled_LGBM_dimension_raw/fold1.json',
    )]
    rf_depth = '不设最大深度' if rf['max_depth'] is None else f"最大深度 {rf['max_depth']}"
    rf_sampling = '每棵树有放回抽样' if rf['bootstrap'] else '每棵树使用全部训练行'
    values = [
        ('参数', '随机森林', 'XGBoost', 'LightGBM'),
        ('树数 / 提升轮数', f"{rf['n_estimators']} 棵树", f"{xgb['n_estimators']} 轮", f"{lgbm['n_estimators']} 轮"),
        ('树深与学习率', rf_depth, f"深度 {xgb['max_depth']}，学习率 {xgb['learning_rate']:g}",
         f"深度 {lgbm['max_depth']}，最多 {lgbm['num_leaves']} 叶，学习率 {lgbm['learning_rate']:g}"),
        ('叶节点约束', f"至少 {rf['min_samples_leaf']} 个样本", f"Hessian 和至少 {xgb['min_child_weight']:g}",
         f"Hessian 和至少 {lgbm['min_child_weight']:g}，至少 {lgbm['min_child_samples']} 个样本"),
        ('行抽样', rf_sampling, f"逐轮训练行抽样比例 {xgb['subsample']:.0%}",
         f"逐轮训练行抽样比例 {lgbm['subsample']:.0%}"),
        ('特征抽样', f"每次分裂候选特征比例 {rf['max_features']:g}", f"每棵树特征抽样比例 {xgb['colsample_bytree']:g}",
         f"每棵树特征抽样比例 {lgbm['colsample_bytree']:g}"),
        ('损失与正则', '平方误差分裂准则', f"平方误差，L1={xgb['reg_alpha']:g}，L2={xgb['reg_lambda']:g}",
         f"L2 回归，L1={lgbm['reg_alpha']:g}，L2={lgbm['reg_lambda']:g}"),
    ]
    widths = (2.47, 3.96, 3.96, 4.29)
    row_height = .55
    frame = slide.shapes.add_table(len(values), len(widths), Inches(.66), Inches(1.69),
                                   Inches(sum(widths)), Inches(len(values) * row_height))
    table = frame.table
    table.first_row = table.horz_banding = False
    for column, width in zip(table.columns, widths):
        column.width = Inches(width)
    for i, record in enumerate(values):
        table.rows[i].height = Inches(row_height)
        for j, value in enumerate(record):
            cell = table.cell(i, j)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left, cell.margin_right = Inches(.14), Inches(.10)
            cell.margin_top = cell.margin_bottom = Inches(.04)
            cell.fill.solid()
            cell.fill.fore_color.rgb = color('E8EFF4' if i == 0 else ('F5F8FA' if i % 2 == 0 else 'FFFFFF'))
            paragraph = cell.text_frame.paragraphs[0]
            run = paragraph.add_run()
            run.text = value
            typeface(run, 15, INK if i == 0 or j == 0 else TEXT, bold=i == 0 or j == 0)

    rule(slide, .66, 5.82, 14.68)
    textbox(slide, '参数来源', .66, 6.06, 6.95, .38, 18, INK, True)
    textbox(slide, '随机森林沿用早期设置，XGBoost 采用原 24 情景模型。\nLightGBM 对齐主要提升参数，并启用逐轮行抽样。',
            .66, 6.56, 7.10, .96, 15, TEXT)
    rule(slide, 7.92, 6.03, .012, 1.62)
    textbox(slide, '每折怎么训练', 8.18, 6.06, 7.16, .38, 18, INK, True)
    textbox(slide, '固定参数后，4 折训练，1 折只评分。\n两套输入各轮换 5 次，汇总折外预测（OOF）。',
            8.18, 6.56, 7.16, .96, 15, TEXT)
    footer(slide, f"三种模型的随机种子均为 {rf['random_state']}。四维、18 指标和四维加缓冲实验均使用各自固定的模型参数。")

    details = [
        f"随机森林沿用项目早期配置。训练 {rf['n_estimators']} 棵树，采用平方误差分裂准则与 Bootstrap 抽样。"
        f"{rf_depth}，叶节点至少 {rf['min_samples_leaf']} 个样本，每次分裂候选特征比例为 {rf['max_features']:g}。",
        f"XGBoost 采用原 24 情景模型的平方误差回归和直方图建树配置。训练 {xgb['n_estimators']} 轮，"
        f"最大深度 {xgb['max_depth']}，学习率 {xgb['learning_rate']:g}，最小叶 Hessian 和 {xgb['min_child_weight']:g}。"
        f"行与特征抽样比例为 {xgb['subsample']:g} 和 {xgb['colsample_bytree']:g}，叶权重的 L1 和 L2 分别为 "
        f"{xgb['reg_alpha']:g} 和 {xgb['reg_lambda']:g}。",
        f"LightGBM 用 GBDT 做 L2 回归，对齐提升轮数、树深、学习率、Hessian 阈值、抽样比例和正则参数。"
        f"另设每棵树最多 {lgbm['num_leaves']} 叶、叶最小样本数 {lgbm['min_child_samples']} 个、"
        f"直方图最大分箱数 {lgbm['max_bin']}，并用 subsample_freq={lgbm['subsample_freq']} 启用每轮行抽样。",
        f"同一算法的超参数在训练前固定，随机种子 {rf['random_state']}。本次采用固定配置评估，没有做超参数搜索或早停。"
        '每轮使用四个空间折训练，剩余一折只生成折外预测并评分。以第 1 折为例，训练用 131,928 条记录，留出评估用 33,000 条记录。'
        '四维和 18 指标分别轮换五次。四维缓冲检验保留模型参数和留出折，只移除邻近留出网格的训练记录。',
    ]
    notes(slide, details)
    return title, [
        '随机森林沿用早期配置，XGBoost 采用原 24 情景模型。LightGBM 对齐 XGBoost 的主要提升参数。',
        f"三种模型的训练规模分别是 {rf['n_estimators']} 棵树、{xgb['n_estimators']} 轮和 {lgbm['n_estimators']} 轮。",
        '固定参数后，用 4 折训练、1 折评估。两套输入各轮换 5 次，再汇总折外结果。',
    ], details


def slide_performance(deck, scores):
    title = '多算法预测性能与泛化能力'
    slide = heading(deck, title, '空间折外预测对照 HEVA 原始风险，六个面板使用共同坐标与密度色标。', 3)
    picture(slide, 'oof_reconstruction_comparison', .63, 1.48, 10.87, 6.18)
    rule(slide, 11.66, 1.91, .012, 5.45)
    textbox(slide, '四维输入 · 5 格缓冲', 11.89, 2.02, 3.5, .43, 18, INK, True)
    buffer_rows = [(MODEL_SHORT[m], f"{scores[m, 'dimension', 5]['r2']:.4f}",
                    f"{scores[m, 'dimension', 5]['rmse']:.5f}") for m in MODEL_NAMES]
    comparison_table(slide, 11.89, 2.74, [1.42, .86, 1.15], ['模型', 'R²', 'RMSE'], buffer_rows, 'XGBoost')
    textbox(slide, '标准空间五折 · 最低 RMSE', 11.89, 4.99, 3.52, .35, 15, INK, True)
    textbox(slide, '四维输入       RF\n18 指标输入  XGBoost', 11.89, 5.49, 3.52, .86, 14, TEXT)
    textbox(slide, '增设缓冲后三模型的 RMSE 均上升。', 11.89, 7.08, 3.42, .6, 13, MUTED)
    footer(slide, '目标为固定事件配置集合的 HEVA 原始风险。分数衡量空间留出条件下的重构精度。')
    detail = []
    for level, buffer, label in [('dimension', 0, '四维输入'), ('indicator', 0, '18 指标输入'),
                                 ('dimension', 5, '四维输入加 5 格缓冲')]:
        results = '，'.join(f"{MODEL_SHORT[m]} R²={scores[m, level, buffer]['r2']:.4f}、"
                            f"RMSE={scores[m, level, buffer]['rmse']:.5f}" for m in MODEL_NAMES)
        detail.append(label + '为' + results + '。')
    note = [*detail, '散点颜色为对数密度，虚线是 1∶1。每个面板都含 164,928 条折外记录。5 格缓冲只改变训练样本，测试样本完全相同。'
            '整体 R² 和 RMSE 由合并的 OOF 预测计算。三类模型的最优排名随输入层级和缓冲设置变化。']
    notes(slide, note)
    return title, detail, note


def slide_attribution(deck, importance, correlation, high_ale):
    title = '城市风险的多因素交互与空间归因'
    exposure = [float(r['share']) for r in importance if r['feature_set'] == 'dimension' and r['feature'] == 'F_E'
                and r['buffer_grid_cells'] == '0']
    exposure_text = f'{min(exposure):.1%}–{max(exposure):.1%}'
    subtitle = f'暴露度 E 在三模型的四维 OOF SHAP 中均居首，占各维度平均绝对贡献之和的 {exposure_text}。'
    slide = heading(deck, title, subtitle, 4)
    picture(slide, 'dimension_shap_comparison', .58, 1.46, 14.87, 3.10)
    rule(slide, .68, 4.61, 14.66)
    picture(slide, 'ale_H_E_xgb', .62, 4.67, 4.73, 3.45)
    picture(slide, 'exposure_attribution_xgb', 5.30, 4.67, 4.68, 3.45)
    rule(slide, 10.19, 5.17, .012, 2.55)
    textbox(slide, '危险性 × 暴露度', 10.44, 5.05, 4.74, .38, 17, INK, True)
    textbox(slide, f'最高 H 与最高 E 分位组合的二阶 ALE\n在三模型中为 +{min(high_ale):.4f} 至 +{max(high_ale):.4f}。',
            10.44, 5.49, 4.77, .86, 14, TEXT)
    textbox(slide, '暴露度空间格局', 10.44, 6.61, 4.72, .41, 17, INK, True)
    textbox(slide, f'RF、LightGBM 的平均 E–SHAP 图\n与 XGBoost 的 Spearman ρ 为 {correlation[0]:.4f}、{correlation[1]:.4f}。',
            10.44, 7.04, 4.72, .61, 14, TEXT)
    rankings, first_three = [], []
    for model in MODEL_NAMES:
        rank = sorted((r for r in importance if r['feature_set'] == 'indicator' and r['model'] == model),
                      key=lambda r: int(r['rank']))
        first_three.append(tuple(r['feature'] for r in rank[:3]))
        features = '、'.join(f"{r['feature']}（{float(r['share']):.1%}）" for r in rank[:3])
        rankings.append(f'{MODEL_SHORT[model]} 的前三项为 {features}')
    if len(set(first_three)) == 1:
        textbox(slide, '18 指标前三位均为 ' + '、'.join(first_three[0]) + '。',
                10.44, 7.78, 4.72, .32, 13, TEAL, True)
    footer(slide, '背景条对应上轴，蜂群对应下轴。下排展示 XGBoost。18 指标 SHAP 与三模型空间图见配套图件。')
    note = [
        'SHAP 从每条记录所在的空间测试折取得。上条形轴是平均绝对 OOF SHAP。下蜂群轴是每条记录的有符号贡献，点色按每个输入自身取值从低到高。各方法的共同对照图使用 XGBoost 的变量排列和共同横轴。',
        subtitle + ' 18 指标模型中，' + '。'.join(rankings) + '。',
        'ASSET、PD、RTOT 分别为建筑体积密度、人口密度和过程累计降水的归一化得分。',
        '累积局部效应（ALE）由各折模型计算。H×E 使用全体留出记录的共同八分位切点，先对每个二维箱的四角作局部混合差分，再累积并去除两个一阶项，最后按箱记录数中心化。'
        '最高 H 与最高 E 箱同步呈正效应。下方空间图取每网格的 24 情景有符号 E–SHAP 均值。两种量用于解释这些树模型学习到的风险函数。',
    ]
    notes(slide, note)
    highlights = [subtitle,
        f'最高 H 与最高 E 分位组合的二阶 ALE 为 +{min(high_ale):.4f} 至 +{max(high_ale):.4f}。',
        f'RF 和 LightGBM 的平均 E–SHAP 空间图与 XGBoost 的 Spearman ρ 分别为 {correlation[0]:.4f} 与 {correlation[1]:.4f}。']
    highlights.append('18 指标模型中，' + '。'.join(rankings) + '。')
    return title, highlights, note


def slide_hotspots(deck, frequency, cases, spread):
    title = '气象敏感型风险热点识别'
    baseline, lgbm = frequency['HEVA'], frequency['LGBM']
    slide = heading(deck, title, '各情景选取风险最高的 688 个网格（约前 10%），统计各网格在 24 个情景中的入选次数。', 5)
    picture(slide, 'hotspot_frequency_and_prediction', .54, 1.55, 11.14, 5.55)
    rule(slide, 11.76, 1.92, .012, 5.53)
    textbox(slide, f"{baseline['persistent']} 常驻   {baseline['potential']} 潜在", 11.99, 1.93, 3.52, .55, 22, TEAL, True)
    textbox(slide, '常驻为 24 次，潜在为 1–23 次。', 11.99, 2.56, 3.37, .57, 13.5, MUTED)
    textbox(slide, '潜在热点 · 四维 OOF', 11.99, 3.29, 3.35, .39, 16, INK, True)
    table = [(MODEL_SHORT[name], f"{float(frequency[name]['potential_recall']):.1%}",
              f"{float(frequency[name]['potential_precision']):.1%}") for name in MODEL_NAMES]
    comparison_table(slide, 11.99, 3.85, [1.38, 1.0, 1.0], ['模型', '召回率', '精确率'], table, 'LightGBM')
    textbox(slide, f"LightGBM 识别出 {lgbm['potential_overlap']} / {baseline['potential']} 个 HEVA 潜在热点。",
            11.99, 6.05, 3.38, .98, 14, TEXT)
    textbox(slide, f"潜在热点的原始风险 P90–P10 中位数为 {spread['potential']:.4f}。", .70, 7.42, 10.88, .42, 16, INK, True)
    footer(slide, '频次为 24 组 WRF–FDDA 配置的等权计数。风险排序切换同时受本格与其他网格的气象变化影响。')
    jaccard = {m: median(float(r['jaccard']) for r in cases if r['model'] == m) for m in MODEL_NAMES}
    bullet = [f"HEVA 识别出 {baseline['persistent']} 个常驻热点和 {baseline['potential']} 个潜在热点。潜在指 24 情景中入选 1–23 次。",
              f"LightGBM 正确识别 {lgbm['potential_overlap']} 个 HEVA 潜在热点，召回率 {float(lgbm['potential_recall']):.1%}、"
              f"精确率 {float(lgbm['potential_precision']):.1%}。",
              '逐情景 Top 688 的 Jaccard 中位数为' + '，'.join(f"{MODEL_SHORT[m]} {v:.3f}" for m, v in jaccard.items()) + '。']
    note = [*bullet,
            f"潜在热点组原始风险 P90–P10 的组内中位数为 {spread['potential']:.4f}，常驻组为 {spread['persistent']:.4f}，"
            f"从未入选组为 {spread['never']:.4f}。这里的气象敏感对应固定社会背景下的相对排序切换，风险振幅另以 P90–P10 表示。",
            '每个情景的 HEVA 和模型排序均固定选择 688 个网格，风险并列时优先原始网格 ID 较大者。四维模型预测由空间留出模型给出。']
    notes(slide, note)
    return title, bullet, note


def write_slide_copy(pages):
    text = ['# 上海台风风险的机器学习结果', '']
    for page, (title, bullets, note) in enumerate(pages, 1):
        text.extend([f'## 第 {page} 页 · {title}', '', *[f'- {line}' for line in bullets], '', '讲稿', '', *note, ''])
    (OUT / '五页PPT结果内容.md').write_text('\n'.join(text), encoding='utf-8')


def main():
    metrics = {(row['model'], row['feature_set'], int(row['buffer_grid_cells'])): {
        k: float(row[k]) for k in ('r2', 'rmse')} for row in rows('metrics_comparison') if row['scenario'] == 'pooled'}
    importance = rows('importance_comparison')
    if {r['model'] for r in importance if r['feature_set'] == 'indicator'} != set(MODEL_NAMES):
        raise ValueError('18-indicator comparison is not ready')
    correlation = [float(r['spearman']) for r in rows('exposure_attribution_vs_xgboost') if r['model'] != 'XGB']
    high_ale = [float(r['ale']) for r in rows('ale_interaction_H_E') if r['h_bin'] == r['e_bin'] == '8']
    frequency = {r['model']: r for r in rows('hotspot_frequency_validation')}
    spread = json.loads((OUT / 'hotspot_definition.json').read_text())['median_risk_spread']
    deck = Presentation()
    deck.slide_width, deck.slide_height = Inches(16), Inches(9)
    deck.core_properties.title = '上海台风风险的机器学习结果'
    deck.core_properties.subject = '24 情景 HEVA 的 RF、XGBoost、LightGBM 空间折外结果'
    pages = [slide_one(deck), slide_parameters(deck), slide_performance(deck, metrics),
             slide_attribution(deck, importance, correlation, high_ale),
             slide_hotspots(deck, frequency, rows('hotspot_case_validation'), spread)]
    output = OUT / '上海台风风险_三算法对比_五页.pptx'
    output.parent.mkdir(parents=True, exist_ok=True)
    deck.save(output)
    write_slide_copy(pages)
    reloaded = Presentation(output)
    assert len(reloaded.slides) == 5 and all(s.notes_slide.notes_text_frame.text.strip() for s in reloaded.slides)
    print(output, flush=True)


if __name__ == '__main__':
    main()
