from typing import Optional, Dict, List

from transformers import AutoModelForTokenClassification, AutoTokenizer

from configuration.config import *
import re
import pymysql
from rapidfuzz import fuzz

from runner.predict import predictor

"""
    1.进行预测
    2.处理预测结果
    3.对预测结果进行校验
    4.更新预测结果
    5.返回
"""


def address_alignment(texts: list[str], model, tokenizer, label_names=LABELS, mysql_config=MYSQL_CONFIG):
    # 1.进行预测, todo 这里先用静态数据代替
    # 2.处理预测结果
    predict_res = predictor(texts, model, tokenizer, label_names)
    ner_address = address_extract(texts, predict_res)
    # 3.对预测结果进行校验
    correct_address = address_check(texts, ner_address, mysql_config)
    final_results = []
    for ner_addr, corr_addr in zip(ner_address, correct_address):
        merged = ner_addr.copy()
        merged.update(corr_addr)
        final_results.append(merged)
    return final_results, ner_address


def address_extract(texts: List[str], predict_res):
    # print(texts)
    # # print(res)
    address: dict[str, Optional[str]] = {
        "prov": None,
        "city": None,
        "district": None,
        "town": None,
        "detail": None,
        "name": None,
        "phone": None,
    }
    match_labels = [[label[2:] for label in labels] for labels in predict_res]
    result = []
    for i, labels in enumerate(match_labels):
        start = 0
        address = address.copy()
        text = texts[i]
        for end, label in enumerate(labels):  # 遍历的是一条数据的所有标签
            # 如果到结尾或者下一位跟当前的标签类型已经不一样了
            if (end == len(labels) - 1) or (labels[end + 1] != labels[start]):
                address[label] = text[start:end + 1]
                start = end + 1
        result.append(address)
    return result


def address_check(
        texts: List[str],
        addresses: List[Dict[str, Optional[str]]],
        mysql_config: Dict
) -> List[Dict[str, Optional[str]]]:
    """批量地址校验（逐个处理）"""
    results = []
    for text, address in zip(texts, addresses):
        # 电话校验（不变）
        if address.get("phone"):
            if not (len(address["phone"]) == 11 and address["phone"].isdigit() and address["phone"][0] == "1"):
                pattern = r"^(?:\+?\d{1,4}[-.\s]?)?(\(?\d{2,4}\)?[-.\s]?)?\d{6,11}$"
                if not re.match(pattern, address["phone"]):
                    address["phone"] = None

        # 无地址部件，直接返回
        if all(address.get(k) is None for k in ["prov", "city", "district", "town"]):
            results.append({k: None for k in ["prov", "city", "district", "town"]})
            continue

        # 地址校验
        try:
            region_type_ids = [2, 3, 4, 5]
            region_type_names = ['prov', 'city', 'district', 'town']
            params_list = [
                (i, address.get(k))
                for i, k in zip(region_type_ids, region_type_names)
            ]
            params_list.extend([
                (2, address.get("city")),
                (3, address.get("district")),
                (3, address.get("district")),
            ])
            params_list = [
                (typ, f"%{val}%")
                for typ, val in params_list
                if val
            ]

            if not params_list:
                results.append({k: None for k in region_type_names})
                continue
            placeholders = "(region_type=%s and name like %s)"
            sql = f"select full_name from region where {placeholders}" + f"or {placeholders}" * (len(params_list) - 1)
            params = [param for par in params_list for param in par]
            # 连接数据库
            with pymysql.connect(**mysql_config) as conn:
                with conn.cursor(pymysql.cursors.DictCursor) as cursor:
                    cursor.execute(sql, params)
                    rows = cursor.fetchall()
                    prefixes = [row['full_name'].split(" ") for row in rows if row['full_name']]
            # 只要省市区镇
            address_chains = [prefix[:4] for prefix in prefixes if len(prefix) > 2]
            # 处理结果
            address_text = [''.join(chain) for chain in address_chains]
            # 处理非空数据
            if not address_text:
                results.append({k: None} for k in region_type_names)
                continue
            # 进行匹配
            scores = [fuzz.ratio(candidate, text) for candidate in address_text]
            best_idx = scores.index(max(scores))
            best_result = address_chains[best_idx]

            correct = {k: None for k in region_type_names}
            correct.update(zip(region_type_names, best_result))
            results.append(correct)
        except Exception as e:
            print(f"数据库校验失败{e}")
            return results

    return results


if __name__ == '__main__':
    global_texts = [
        "中国浙江省杭州市余杭区葛墩路27号楼傅婷15830444519",
        "北京市市辖区通州区永乐店镇27号楼汪明13334219987",
        "高霞 13139243427北京市市辖区东风街道27号楼",
        "新疆维吾尔自治区划"
    ]
    model = AutoModelForTokenClassification.from_pretrained(MODEL_DIR / "best_model_f1")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR / "best_model_f1")
    address_list, predict_data = address_alignment(global_texts, model, tokenizer)
    for orgin_text, address_list in zip(predict_data, address_list):
        print(orgin_text)
        print(address_list)
        print()
