from datasets import load_dataset
from transformers import AutoTokenizer
from configuration.config import *


def process_data():
    data = load_dataset('json', data_files=f'{DATA_ROW_DIR}/data.jsonl')

    dataset_dict = data['train'].train_test_split(test_size=0.2, shuffle=True)
    dataset_dict['test'], dataset_dict['valid'] = dataset_dict['test'].train_test_split(test_size=0.5,
                                                                                        shuffle=True).values()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    print(dataset_dict)

    from datasets import ClassLabel

    print(dataset_dict['train'][0].keys())

    label_feature = ClassLabel(names=LABELS)

    def batch_encoder(example):

        inputs = tokenizer(
            text=example['text'],
            is_split_into_words=True,
            truncation=True,
            max_length=128,
            padding=False,
            return_tensors=None
            # return_tensors='pt'
        )

        all_labels = []
        # 在 batched 里先把字符串标签转成整数（如果已经是整数就跳过或保持）
        converted_labels = []
        for label_list in example["labels"]:
            if isinstance(label_list[0], str):  # 如果还是字符串
                converted = [label_feature.str2int(l) for l in label_list]
            else:
                converted = label_list
            converted_labels.append(converted)
        for i in range(len(example["text"])):
            # 原始词：[我，在，朝阳区]
            # 分词后：[我，在，朝，阳，区]
            # word_ids：[0,  1,  2,  2,  2]
            word_ids = inputs.word_ids(batch_index=i)
            label_seq = converted_labels[i]
            aligned = []
            for word_idx in word_ids:
                if word_idx is None:
                    aligned.append(-100)
                else:
                    aligned.append(label_seq[word_idx])  # 所有 subword 继承同一个标签
            all_labels.append(aligned)

        inputs["labels"] = all_labels
        return inputs

    datas = {
        k: v.map(
            batch_encoder, batched=True, remove_columns=['text']
        )
        for k, v in dataset_dict.items()
    }
    print(datas['train'][0])
    for type in ['train', 'test', 'valid']:
        save_path = DATA_PROCESSED_DIR / type
        datas[type].save_to_disk(str(save_path))


if __name__ == '__main__':
    process_data()
