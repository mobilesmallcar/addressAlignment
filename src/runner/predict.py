# 加载最优模型
from configuration.config import *
from transformers import AutoModelForTokenClassification, AutoTokenizer
import torch


@torch.inference_mode()
def predictor(
        text: str | list[str],
        model,
        tokenizer,
        label_names: list[str],
        batch_size=32,
):
    device = next(model.parameters()).device
    model.eval()

    texts = [text] if isinstance(text, str) else text
    res = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i: i + batch_size]
        # 去掉空格後按字符拆分（與訓練一致）
        batch_words = [list(t.replace(" ", "")) for t in batch]

        tokenized = tokenizer(
            batch_words,
            max_length=128,
            truncation=True,
            padding=True,
            return_tensors="pt",
            is_split_into_words=True,
        ).to(device)

        outputs = model(tokenized["input_ids"], tokenized["attention_mask"])
        preds = torch.argmax(outputs.logits, dim=-1)  # [batch, seq_len]

        # 過濾掉 [CLS] [SEP] 等特殊 token 的預測
        filtered_preds = []
        for j, label_seq in enumerate(preds):
            word_ids = tokenized.word_ids(batch_index=j)
            pred_labels = [
                label_names[label_seq[k].item()]
                for k in range(1, len(word_ids))  # 從 1 開始，跳過 [CLS]
                if word_ids[k] is not None and word_ids[k] != word_ids[k - 1]  # 只取每個詞的第一個 token
            ]
            filtered_preds.append(pred_labels)

        for original_text, labels in zip(batch, filtered_preds):
            # original_text：原始字符串，比如 "曹秀华13214730055"（注意是连在一起的字符串，不是列表）
            # labels：前面过滤后的词级标签列表，比如 ["B-name", "I-name", "E-name", "B-phone", ...]

            char_labels = []  # 用来存最终的逐字符标签
            label_idx = 0  # 指向当前要用的词级标签索引

            for char in original_text:  # 逐个字符遍历原始文本
                if char == " ":  # 如果是空格，直接打 "O"（非实体）
                    char_labels.append("O")
                elif label_idx < len(labels):  # 如果还有词级标签可用
                    char_labels.append(labels[label_idx])  # 用当前词的标签
                    label_idx += 1  # 移到下一个词的标签
                else:
                    # 标签用完了，后面的字符都填 "O"
                    char_labels.append("O")

            # 防止万一多生成标签，截断到原始文本长度
            char_labels = char_labels[:len(original_text)]

            res.append(char_labels)  # 把这条样本的字符级标签存起来

    return res[0] if isinstance(text, str) else res




if __name__ == '__main__':
    best_model_name = "best_model_f1"
    # 模型分词器加载
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR / best_model_name)
    model = AutoModelForTokenClassification.from_pretrained(MODEL_DIR / best_model_name)
    # 43 29 -> 37 37

    # texts = [
    #     "郎娟13439546222袍江工业区中兴大道康宁路000号绍兴宝顺汽车销售服务有限公司",
    #     "黄萍18758218469梅川路000号履坦镇便民服务中心",
    # ]

    texts = [
        "中国浙江省杭州市余杭区葛墩路27号楼傅婷15830444519",
        "北京市市辖区通州区永乐店镇27号楼汪明13334219987",
        "高霞 13139243427北京市市辖区东风街道27号楼",
        "新疆维吾尔自治区划阿拉尔市金杨镇27号楼 刘燕 14727827196",
        "甘肃省南市文县碧口镇27号楼陈桂兰 13939269190",
        "陕西省渭南市华阴市罗镇27号楼 赵鑫15687584092",
        "邱金凤18582166250西藏自治区拉萨市墨竹工卡县工卡镇27号楼",
        "广州市花都区花东镇27号楼张荣18736672007",
    ]
    # texts = [
    #     '新疆维吾尔自治区划阿拉尔市金杨镇27号楼 刘燕 14727827196'
    # ]

    # predictor(texts, model, tokenizer)
    res = predictor(texts, model, tokenizer, LABELS)
    # print(res)
    for ts, rs in zip(texts, res):
        for t, r in zip(ts, rs):
            print(t, r)
        print()