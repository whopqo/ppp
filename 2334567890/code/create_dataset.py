# -*- coding: utf-8 -*-
# 中文情感分类数据集制作
# 这个脚本用来生成我们需要的训练数据，包含正面和负面评论

import random
import re
import pandas as pd
import jieba
from collections import Counter

random.seed(42)

# ============================================================
# 准备词汇库 —— 造数据用的原料
# ============================================================

# 产品类型和它们的评价维度（尽量多写了几种）
PRODUCTS = {
    "手机": ["屏幕", "电池", "拍照", "系统", "信号", "外观", "充电速度", "流畅度"],
    "耳机": ["音质", "降噪", "佩戴舒适度", "低音", "蓝牙连接", "续航"],
    "电脑": ["性能", "散热", "键盘手感", "屏幕色彩", "重量", "续航"],
    "衣服": ["面料", "版型", "做工", "色差", "尺码", "透气性"],
    "食品": ["口感", "味道", "新鲜度", "包装密封", "分量", "保质期"],
    "护肤品": ["质地", "吸收速度", "保湿效果", "香味", "温和度", "成分"],
    "家具": ["材质", "稳固性", "安装难度", "气味", "尺寸", "做工"],
    "书籍": ["内容深度", "纸张质量", "印刷清晰度", "排版", "翻译质量", "实用性"],
}

# 正面词和负面词（想了很久凑了这些）
POS_WORDS = ["好", "棒", "不错", "优秀", "出色", "完美", "满意", "惊喜", "推荐", "值得",
             "赞", "给力", "靠谱", "好用", "耐用", "舒适", "精致", "流畅", "清晰"]
NEG_WORDS = ["差", "糟", "烂", "失望", "糟糕", "差劲", "不行", "难受", "坑", "不值",
             "粗糙", "难用", "卡顿", "模糊", "刺鼻", "过敏", "损坏", "变形", "褪色"]

# 连接词 —— 用来让句子读起来更自然
MIXED_TRANS = ["不过", "但是", "然而", "就是", "唯一的缺点是", "有一点不太满意",
               "总体来说还行,但", "大部分满意,只是", "基本上不错,就是"]
POS_TRANS = ["而且", "另外", "还有", "特别值得说的是", "更让人惊喜的是", "值得一提的是"]
NEG_TRANS = ["更糟糕的是", "而且", "另外", "还有就是", "不仅如此", "最让人受不了的是"]


def add_noise(text, prob=0.15):
    """随机加点噪声，模拟真实用户打字时的错误，让数据不那么干净"""
    if random.random() > prob:
        return text
    noise_type = random.randint(1, 4)
    chars = list(text)
    if len(chars) < 10:
        return text
    pos = random.randint(0, len(chars) - 1)
    if noise_type == 1 and len(chars) > 3:  # 模拟少打了一个字
        del chars[pos]
    elif noise_type == 2:  # 模拟多打了一个常见的字
        chars.insert(pos, random.choice("的了是我就也这不"))
    elif noise_type == 3:  # 模拟手抖重复打了同一个字
        chars.insert(pos, chars[min(pos, len(chars) - 1)])
    elif noise_type == 4 and pos < len(chars) - 1:  # 模拟打错了顺序
        chars[pos], chars[pos + 1] = chars[pos + 1], chars[pos]
    return ''.join(chars)


# ============================================================
# 生成不同类型的评论
# ============================================================

def gen_pure_pos():
    """纯好评 —— 就是怎么看都好的那种"""
    prod = random.choice(list(PRODUCTS.keys()))
    aspects = random.sample(PRODUCTS[prod], min(4, len(PRODUCTS[prod])))
    a1, a2, a3 = aspects[0], aspects[1], aspects[2]
    pos = random.choice

    # 准备了几种不同的好评模板
    tpls = [
        f"{prod}用了一阵子了,{a1}很{pos(POS_WORDS)},{a2}也{pos(POS_WORDS)},"
        f"{pos(POS_TRANS)},{a3}的表现{pos(POS_WORDS)}。总体{pos(POS_WORDS)},值得{pos(['推荐','购买','入手'])}。",

        f"买了{prod}之后体验{pos(POS_WORDS)},{pos(POS_TRANS)},{a1}真的{pos(POS_WORDS)}。"
        f"{a2}方面也很{pos(POS_WORDS)},比之前用的{pos(list(PRODUCTS.keys()))}好多了。",

        f"这个{prod}性价比{pos(POS_WORDS)},{a1}{pos(POS_WORDS)},{a2}{pos(POS_WORDS)}。"
        f"物流也快,包装{pos(POS_WORDS)},整体{pos(POS_WORDS)}的一次购物。",

        f"第三次回购{prod}了,品质一直{pos(POS_WORDS)},{a1}{pos(POS_WORDS)},"
        f"{a2}也{pos(POS_WORDS)},从来没有让我失望过。{pos(POS_WORDS)}！",

        f"{prod}上手简单,{a1}{pos(POS_WORDS)},{a2}也很{pos(POS_WORDS)}。"
        f"客服态度{pos(POS_WORDS)},售后{pos(POS_WORDS)},{pos(['强烈推荐','五星好评','必入'])}。",
    ]
    return random.choice(tpls)


def gen_pure_neg():
    """纯差评 —— 一肚子火的那种"""
    prod = random.choice(list(PRODUCTS.keys()))
    aspects = random.sample(PRODUCTS[prod], min(4, len(PRODUCTS[prod])))
    a1, a2, a3 = aspects[0], aspects[1], aspects[2]
    pos = random.choice

    tpls = [
        f"{prod}用了没几天,{a1}就很{pos(NEG_WORDS)},{a2}也{pos(NEG_WORDS)},"
        f"{pos(NEG_TRANS)},{a3}更{pos(NEG_WORDS)}。总体{pos(NEG_WORDS)},后悔买了。",

        f"买{prod}之前被好评骗了,到手发现{a1}{pos(NEG_WORDS)},"
        f"{pos(NEG_TRANS)},{a2}完全{pos(NEG_WORDS)},和宣传差距太大了。",

        f"这个{prod}质量{pos(NEG_WORDS)},{a1}{pos(NEG_WORDS)},{a2}{pos(NEG_WORDS)}。"
        f"找客服也不理,售后{pos(NEG_WORDS)},体验{pos(NEG_WORDS)}透了。",

        f"第一次买{prod}就踩雷,{a1}{pos(NEG_WORDS)},{a2}也{pos(NEG_WORDS)}。"
        f"{pos(NEG_TRANS)},用了没几天{a3}就{pos(['坏了','出问题了','不行了'])}。{pos(NEG_WORDS)}！",

        f"{prod}完全不值这个价,{a1}{pos(NEG_WORDS)},{a2}更是{pos(NEG_WORDS)}。"
        f"物流{pos(NEG_WORDS)},包装{pos(NEG_WORDS)},整体体验{pos(NEG_WORDS)}。",
    ]
    return random.choice(tpls)


def gen_mixed_review(label):
    """好坏参半的评论 —— 更接近真实情况
    label=1表示总体还是正面的，label=0表示总体是负面的"""
    prod = random.choice(list(PRODUCTS.keys()))
    aspects = random.sample(PRODUCTS[prod], min(3, len(PRODUCTS[prod])))
    a1, a2, a3 = aspects[0], aspects[1], aspects[2]
    pos = random.choice

    if label == 1:  # 先夸再吐槽小的缺点，瑕不掩瑜
        good_first = [
            f"{prod}整体还是{pos(POS_WORDS)}的,{a1}{pos(POS_WORDS)},{a2}也{pos(POS_WORDS)}。"
            f"{pos(MIXED_TRANS)},{a3}稍微有点{pos(NEG_WORDS)},瑕不掩瑜吧。",

            f"{a1}确实{pos(POS_WORDS)},{a2}表现也{pos(POS_WORDS)}。"
            f"{pos(MIXED_TRANS)}{a3}方面就{pos(NEG_WORDS)}了一些。不过性价比还是{pos(POS_WORDS)}的。",

            f"用了一个月,{a1}{pos(POS_WORDS)},{a2}也很{pos(POS_WORDS)}。"
            f"{pos(MIXED_TRANS)}{a3}只能说{pos(NEG_WORDS)},不影响整体{pos(POS_WORDS)}的评价。",
        ]
        return random.choice(good_first)
    else:  # 先承认有那么一两个优点，但整体还是很差
        bad_first = [
            f"{prod}{a1}方面还{pos(POS_WORDS)},但也就这一个亮点了。"
            f"{a2}{pos(NEG_WORDS)},{a3}更是{pos(NEG_WORDS)},完全不值。",

            f"当初是冲着{a1}买的,这点确实{pos(POS_WORDS)}。"
            f"{pos(MIXED_TRANS)}{a2}和{a3}的表现就{pos(NEG_WORDS)}了,整体体验{pos(NEG_WORDS)}。",

            f"包装{a1}看着还行,{pos(MIXED_TRANS)}实际用起来{a2}{pos(NEG_WORDS)},"
            f"{a3}也{pos(NEG_WORDS)},感觉被坑了。",
        ]
        return random.choice(bad_first)


def gen_complex_review(label):
    """比较长的详细评价 —— 像那种认真写评价的用户"""
    prod = random.choice(list(PRODUCTS.keys()))
    aspects = random.sample(PRODUCTS[prod], min(5, len(PRODUCTS[prod])))
    pos = random.choice

    if label == 1:
        return (
            f"入手{prod}已经{random.choice(['两周','一个月','一个多月','三个月'])}了,"
            f"来写个详细的评价。首先{aspects[0]}确实{pos(POS_WORDS)},"
            f"比我之前用的{pos(list(PRODUCTS.keys()))}的{aspects[0]}{pos(POS_WORDS)}很多。"
            f"其次{aspects[1]}也很{pos(POS_WORDS)},{pos(POS_TRANS)},{aspects[2]}的表现也{pos(POS_WORDS)}。"
            f"要说不足,{aspects[3]}只能算{pos(['一般','凑合','还行'])},"
            f"{aspects[4]}偶尔会有{pos(['小问题','一点瑕疵','轻微不适'])}。"
            f"但综合来看,这个价位买到这样的{prod},{pos(POS_WORDS)}！会推荐给朋友的。"
        )
    else:
        return (
            f"买{prod}之前做了很多功课,看了不少{pos(POS_WORDS)}的评价才下单的,"
            f"结果还是踩雷了。{aspects[0]}说实话{pos(POS_WORDS)},这一点不否认。"
            f"但{aspects[1]}的表现实在让人{pos(NEG_WORDS)},{pos(NEG_TRANS)}"
            f"{aspects[2]}的问题也很{pos(NEG_WORDS)}。"
            f"更糟糕的是{aspects[3]},用了没{random.choice(['几天','一周'])}就{pos(NEG_WORDS)}了。"
            f"{aspects[4]}方面也{pos(NEG_WORDS)},和详情页描述的完全不同。"
            f"这种{pos(NEG_WORDS)}的体验,绝对不会再买了。"
        )


def gen_short_review(label):
    """短评 —— 随手写的那种，口语化一点"""
    prod = random.choice(list(PRODUCTS.keys()))
    aspects = PRODUCTS[prod]
    a = random.choice(aspects)
    pos = random.choice

    if label == 1:
        tpls = [
            f"这{prod}不错诶,{a}挺{pos(POS_WORDS)}的",
            f"{prod}收到啦,{a}很{pos(POS_WORDS)}！",
            f"好{pos(POS_WORDS)}的{prod},{a}赞",
            f"{prod}还行,{a}比想象中{pos(POS_WORDS)}",
            f"可以,{prod}的{a}{pos(POS_WORDS)},值了",
            f"{a}{pos(POS_WORDS)},{prod}OK的",
            f"还不错,{a}{pos(POS_WORDS)},物流快",
            f"挺好的{prod},{a}{pos(POS_WORDS)}",
        ]
    else:
        tpls = [
            f"{prod}不行,{a}太{pos(NEG_WORDS)}了",
            f"后悔买这{prod},{a}{pos(NEG_WORDS)}",
            f"踩雷了,{prod}的{a}{pos(NEG_WORDS)}",
            f"一般般吧,{a}有点{pos(NEG_WORDS)}",
            f"不推荐这{prod},{a}{pos(NEG_WORDS)},不值",
            f"{a}真的{pos(NEG_WORDS)},别买",
            f"失望,{prod}的{a}果然{pos(NEG_WORDS)}",
            f"这{a}也太{pos(NEG_WORDS)}了吧",
        ]
    return random.choice(tpls)


# ============================================================
# 主流程 —— 收集、清洗、标注、划分
# ============================================================

def collect_raw_data():
    """第一步：生成原始数据"""
    print("=" * 60)
    print("第一步：数据收集 —— 开始造数据啦")
    print("=" * 60)

    all_data = []

    # 每种类型各生成一些
    for _ in range(1800):
        r = random.random()
        if r < 0.5:
            s = gen_pure_pos()
        elif r < 0.8:
            s = gen_complex_review(1)
        else:
            s = gen_short_review(1)
        all_data.append((add_noise(s), 1))

    for _ in range(1800):
        r = random.random()
        if r < 0.5:
            s = gen_pure_neg()
        elif r < 0.8:
            s = gen_complex_review(0)
        else:
            s = gen_short_review(0)
        all_data.append((add_noise(s), 0))

    for _ in range(1200):
        s = gen_mixed_review(1)
        all_data.append((add_noise(s), 1))

    for _ in range(1200):
        s = gen_mixed_review(0)
        all_data.append((add_noise(s), 0))

    random.shuffle(all_data)
    pos_n = sum(1 for _, l in all_data if l == 1)
    neg_n = sum(1 for _, l in all_data if l == 0)

    print(f"  纯正面: 1800, 纯负面: 1800")
    print(f"  混合正面: 1200, 混合负面: 1200")
    print(f"  总共: {len(all_data)} (正面 {pos_n} / 负面 {neg_n})")

    with open("../data/raw_sentences.txt", "w", encoding="utf-8") as f:
        for s, lbl in all_data:
            f.write(f"{lbl}\t{s}\n")
    print("  存好了 → data/raw_sentences.txt")
    return all_data


def clean_text(text):
    """把一条文本洗干净"""
    text = text.strip().replace("\n", "").replace("\r", "")
    # 把全角标点统一成半角，不然看起来很乱
    for full, half in [("！", "!"), ("？", "?"), ("，", ","), ("。", "."),
                       ("；", ";"), ("：", ":"), (""", "\""), (""", "\""),
                       ("（", "("), ("）", ")")]:
        text = text.replace(full, half)
    text = re.sub(r'\s+', '', text)
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)
    return text


def clean_dataset(raw_data):
    """第二步：洗数据 —— 去重、去太短的"""
    print("\n" + "=" * 60)
    print("第二步：数据清洗")
    print("=" * 60)

    seen = set()
    cleaned = []
    stats = {"重复": 0, "过短": 0, "保留": 0}

    for text, label in raw_data:
        text = clean_text(text)
        if len(text) < 6:
            stats["过短"] += 1
            continue
        if text in seen:
            stats["重复"] += 1
            continue
        seen.add(text)
        cleaned.append((text, label))
        stats["保留"] += 1

    for k, v in stats.items():
        print(f"  {k}: {v} 条")
    random.shuffle(cleaned)
    return cleaned


def analyze_and_annotate(cleaned_data):
    """第三步：标注说明 + 统计信息"""
    print("\n" + "=" * 60)
    print("第三步：数据标注与统计")
    print("=" * 60)

    df = pd.DataFrame(cleaned_data, columns=["text", "label"])
    pos_n = (df["label"] == 1).sum()
    neg_n = (df["label"] == 0).sum()
    print(f"\n  标注规则: 1=正面 / 0=负面")
    print(f"  正面 {pos_n} 条 / 负面 {neg_n} 条")

    df["len"] = df["text"].apply(len)
    print(f"  文本长度: 平均 {df['len'].mean():.1f} / 最短 {df['len'].min()} / 最长 {df['len'].max()}")

    all_words = []
    for t in df["text"]:
        all_words.extend(list(jieba.cut(t)))
    print(f"  分词后词汇量: {len(Counter(all_words))}")

    print(f"\n  正面示例:")
    for t in df[df["label"] == 1]["text"].head(3):
        print(f"    [+] {t[:90]}...")
    print(f"\n  负面示例:")
    for t in df[df["label"] == 0]["text"].head(3):
        print(f"    [-] {t[:90]}...")

    return df


def split_and_save(df):
    """第四步：划分训练集验证集测试集，7:1.5:1.5"""
    print("\n" + "=" * 60)
    print("第四步：数据集划分")
    print("=" * 60)

    pos_df = df[df["label"] == 1]
    neg_df = df[df["label"] == 0]

    def split(sub):
        n = len(sub)
        idx = list(range(n))
        random.shuffle(idx)
        n_tr = int(n * 0.70)
        n_va = int(n * 0.15)
        return (sub.iloc[idx[:n_tr]],
                sub.iloc[idx[n_tr:n_tr + n_va]],
                sub.iloc[idx[n_tr + n_va:]])

    p_tr, p_va, p_te = split(pos_df)
    n_tr, n_va, n_te = split(neg_df)

    train = pd.concat([p_tr, n_tr]).sample(frac=1, random_state=42)
    val = pd.concat([p_va, n_va]).sample(frac=1, random_state=42)
    test = pd.concat([p_te, n_te]).sample(frac=1, random_state=42)

    for nm, sub in [("训练集", train), ("验证集", val), ("测试集", test)]:
        print(f"  {nm}: {len(sub)} 条 (正 {(sub['label']==1).sum()} / 负 {(sub['label']==0).sum()})")

    train[["text", "label"]].to_csv("../data/train.csv", index=False, encoding="utf-8-sig")
    val[["text", "label"]].to_csv("../data/val.csv", index=False, encoding="utf-8-sig")
    test[["text", "label"]].to_csv("../data/test.csv", index=False, encoding="utf-8-sig")
    df[["text", "label"]].to_csv("../data/processed_data.csv", index=False, encoding="utf-8-sig")

    print("  数据已保存至 data/ 目录")
    return train, val, test


if __name__ == "__main__":
    raw = collect_raw_data()
    cleaned = clean_dataset(raw)
    df = analyze_and_annotate(cleaned)
    train, val, test = split_and_save(df)
    print(f"\n{'='*60}")
    print(f"搞定！数据集一共 {len(df)} 条标注好的数据")
    print(f"{'='*60}")
