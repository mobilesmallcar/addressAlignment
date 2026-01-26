import evaluate
from transformers import AutoModelForTokenClassification
from datasets import load_from_disk
from configuration.config import *
from transformers import AutoTokenizer, TrainingArguments, Trainer
from transformers import DataCollatorForTokenClassification

training_args = TrainingArguments(
    output_dir=MODEL_DIR,
    overwrite_output_dir=True,

    eval_strategy='steps',
    logging_strategy='steps',
    save_strategy='steps',
    eval_steps=SAVE_STEP,
    logging_steps=SAVE_STEP,
    save_steps=SAVE_STEP,

    # fp16=True,

    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    learning_rate=LEARNING_RATE,
    num_train_epochs=EPOCHES,
    lr_scheduler_type='linear',

    logging_dir=LOG_DIR,
    load_best_model_at_end=True,
    metric_for_best_model='eval_f1',
    greater_is_better=True,  # 不用loss作为指标
    save_total_limit=3,  # 只保留最近 3 个 checkpoint，省磁盘
)
def getdata():
    train_dataset = load_from_disk(DATA_PROCESSED_DIR / "train")
    valid_dataset = load_from_disk(DATA_PROCESSED_DIR / "valid")
    test_dataset = load_from_disk(DATA_PROCESSED_DIR / "test")
    return train_dataset, valid_dataset, test_dataset

def compute_metrics(eval_preds):
    seqeval_metric = evaluate.load("seqeval")
    logits, labels = eval_preds
    predictions = logits.argmax(-1)

    # 移除 -100
    true_predictions = [
        [LABELS[p] for (p, l) in zip(prediction, label) if l != -100]
        for prediction, label in zip(predictions, labels)
    ]
    true_labels = [
        [LABELS[l] for (p, l) in zip(prediction, label) if l != -100]
        for prediction, label in zip(predictions, labels)
    ]

    results = seqeval_metric.compute(predictions=true_predictions, references=true_labels)
    return {
        "precision": results["overall_precision"],
        "recall": results["overall_recall"],
        "f1": results["overall_f1"],
        "accuracy": results["overall_accuracy"],  # 这个是 token-level，可选看
    }

def train():
    model = AutoModelForTokenClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABELS),
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    data_collator = DataCollatorForTokenClassification(
        tokenizer=tokenizer,
        padding=True,
        # label_pad_token_id=-100
    )
    train_dataset, valid_dataset, test_dataset = getdata()
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        compute_metrics=compute_metrics,
        data_collator=data_collator,
        processing_class=tokenizer,
    )
    trainer.train()

    best_checkpoint_path = trainer.state.best_model_checkpoint
    best_f1 = trainer.state.best_metric

    print(f"最佳 F1: {best_f1:.4f}")
    print(f"最佳 checkpoint 路徑: {best_checkpoint_path}")

    # 立刻存成一個好記的獨立資料夾（之後 inference 直接用這個）
    best_save_dir = MODEL_DIR / "best_model_f1"

    trainer.model.save_pretrained(best_save_dir)
    tokenizer.save_pretrained(best_save_dir)

    print(f"最佳模型已保存到: {best_save_dir}")

if __name__ == '__main__':
    train()