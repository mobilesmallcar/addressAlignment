from pathlib import Path

import torch

MYSQL_CONFIG = {
    "host": "127.0.0.1",
    "port": 3306,
    "user": "root",
    "password": "123456",
    "database": "address_alignment",
    "charset": "utf8mb4",
}

# ROOT_DIR = Path(__file__).parent.parent.parent
ROOT_DIR = Path(r'D:\github\A-project-nlp\address_alignment')

# 设置目录
DATA_ROW_DIR = ROOT_DIR / 'data' / 'raw'
DATA_PROCESSED_DIR = ROOT_DIR / 'data' / 'preprocessed'

# 模型目录
MODEL_DIR = ROOT_DIR / 'checkpoint'
# 日志目录
LOG_DIR = ROOT_DIR / 'logs'
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 2.文件
MODEL_NAME = 'uer/roberta-small-wwm-chinese-cluecorpussmall'

# 3.超参数
BATCH_SIZE = 64
LEARNING_RATE = 2e-5
EPOCHES = 10

SAVE_STEP = 500

LABELS = [
    "O",
    "B-prov",
    "I-prov",
    "E-prov",
    "B-city",
    "I-city",
    "E-city",
    "B-district",
    "I-district",
    "E-district",
    "S-district",
    "B-town",
    "I-town",
    "E-town",
    "S-town",
    "B-detail",
    "I-detail",
    "E-detail",
    "S-detail",
    "B-name",
    "I-name",
    "E-name",
    "B-phone",
    "I-phone",
    "E-phone",
]
