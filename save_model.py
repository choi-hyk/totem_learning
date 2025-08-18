import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

import os
from dotenv import load_dotenv

load_dotenv()

MODEL_NAME = os.getenv("MODEL_NAME")
DTYPE = os.getenv("DTYPE", "float16")
SAVE_PATH = os.getenv("SAVE_PATH", "./local_model")

if not MODEL_NAME:
    raise ValueError("MODEL_NAME 환경 변수가 설정되어 있지 않습니다.")
if not DTYPE:
    raise ValueError("DTYPE 환경 변수가 설정되어 있지 않습니다.")
if not SAVE_PATH:
    raise ValueError("SAVE_PATH 환경 변수가 설정되어 있지 않습니다.")


def save_model_to_local():
    """
    Hugging Face 모델을 다운로드하여 로컬에 저장하는 함수.
    """
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        device_map="auto",
        torch_dtype=DTYPE,
        low_cpu_mem_usage=True,
    )

    model.save_pretrained(SAVE_PATH)
    tokenizer.save_pretrained(SAVE_PATH)


if __name__ == "__main__":
    save_model_to_local()
