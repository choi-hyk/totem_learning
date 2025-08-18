from __future__ import annotations

import json
import re
from typing import Literal, List, Dict, Any

import torch
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

from langchain_core.output_parsers import JsonOutputParser, PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFacePipeline

import os
from dotenv import load_dotenv

import random

load_dotenv()

# 로컬 모델 경로
SAVE_PATH = os.getenv("SAVE_PATH")


class Command(BaseModel):
    type: Literal["move", "jump", "turn", "wait", "pick"]
    dir: Literal[
        "NE", "NW", "SE", "SW", "E", "W", "N", "S", "F", "B", "L", "R", "NONE"
    ] = "NONE"
    steps: int = Field(1, ge=1, le=20)
    speed: Literal["slow", "normal", "fast"] = "normal"


class TotemPlan(BaseModel):
    commands: List[Command]
    meta: Dict[str, Any]
    speech: str = Field(
        "", description="A robot-like string representing the plan for the totem."
    )


BASE_INSTRUCTIONS = """
You are a parser for a totem game...
...
"""
FEW_SHOT_EXAMPLES = """
Instruction: move two tiles to the right and then jump left once
JSON: {{ "commands": [ {{ "type": "move", "dir": "R", "steps": 2 }}, {{ "type": "jump", "dir": "L", "steps": 1 }} ] }}
Instruction: go right about three tiles then wait
JSON: {{ "commands": [ {{ "type": "move", "dir": "R", "steps": 3 }}, {{ "type": "wait", "steps": 1 }} ] }}
Instruction: move two tiles to the right, then pick up the rock, and finally jump left
JSON: {{ "commands": [ {{ "type": "move", "dir": "R", "steps": 2 }}, {{ "type": "pick", "dir": "NONE", "steps": 1 }}, {{ "type": "jump", "dir": "L", "steps": 1 }} ] }}
"""
PROMPT = PromptTemplate.from_template(
    BASE_INSTRUCTIONS
    + "\n"
    + FEW_SHOT_EXAMPLES
    + "\nInstruction: {text}\n"
    + "{format_instructions}"
)

DIR_NORM = {
    "r": "R",
    "right": "R",
    "e": "E",
    "l": "L",
    "left": "L",
    "w": "W",
    "n": "N",
    "north": "N",
    "up": "N",
    "s": "S",
    "south": "S",
    "down": "S",
    "ne": "NE",
    "northeast": "NE",
    "north-east": "NE",
    "nw": "NW",
    "northwest": "NW",
    "north-west": "NW",
    "se": "SE",
    "southeast": "SE",
    "south-east": "SE",
    "sw": "SW",
    "southwest": "SW",
    "south-west": "SW",
    "none": "NONE",
}


def generate_robot_speech(commands: List[Dict[str, Any]]) -> str:
    """
    로봇의 동작에 따라 음성 문자열을 생성한다.

    :param commands: 로봇의 동작 명령 리스트
    :return: 생성된 음성 문자열
    """
    speech_parts = []
    for cmd in commands:
        cmd_type = cmd.get("type", "UNKNOWN").upper()
        if cmd_type == "MOVE":
            speech_parts.append("$@!")
        elif cmd_type == "JUMP":
            speech_parts.append("&*()")
        elif cmd_type == "TURN":
            speech_parts.append("(*&^)")
        elif cmd_type == "WAIT":
            speech_parts.append("DCD!")
        else:
            speech_parts.append("!@@!")
    if not speech_parts:
        return ""
    random.shuffle(speech_parts)
    return "".join(speech_parts)


def normalize_and_add_speech(plan: Dict[str, Any], source_text: str) -> Dict[str, Any]:
    """
    명령 계획을 정규화하고 음성 출력을 추가한다.

    :param plan: 정규화할 명령 계획
    :param source_text: 원본 텍스트
    :return: 정규화된 명령 계획 => {"speech": str, "commands": [...], "meta": str}
    """
    if not plan or "commands" not in plan:
        return plan
    out = {"commands": [], "meta": plan.get("meta") or {}}
    for c in plan["commands"]:
        d_raw = str(c.get("dir", "NONE")).strip().lower()
        d_std = DIR_NORM.get(d_raw, c.get("dir", "NONE"))
        out["commands"].append(
            {
                "type": c.get("type"),
                "dir": d_std,
                "steps": int(c.get("steps", 1)),
                "speed": c.get("speed", "normal"),
            }
        )
    out["meta"]["source_text"] = out["meta"].get("source_text") or source_text
    out["speech"] = generate_robot_speech(out["commands"])
    return out


def extract_last_json(text: str):
    """
    주어진 텍스트에서 마지막 JSON 객체를 추출한다.

    :param text: 원본 텍스트
    :return: 추출된 JSON 객체 또는 None
    """
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S | re.I)
    if m:
        text = m.group(1)
    end = text.rfind("}")
    if end == -1:
        return None
    depth = 0
    for i in range(end, -1, -1):
        ch = text[i]
        if ch == "}":
            depth += 1
        elif ch == "{":
            depth -= 1
            if depth == 0:
                candidate = text[i : end + 1]
                try:
                    return json.loads(candidate)
                except Exception:
                    break
    return None


def build_local_llm() -> HuggingFacePipeline:
    """
    LangChain의 Hugging Face Pipeline을 사용하여 로컬 LLM을 빌드한다.
    """
    tokenizer = AutoTokenizer.from_pretrained(SAVE_PATH, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        SAVE_PATH,
        device_map="auto",
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
    )
    gen_pipe = pipeline(
        task="text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=384,
        do_sample=False,
        temperature=None,
        return_full_text=False,
        truncation=True,
    )
    return HuggingFacePipeline(pipeline=gen_pipe)


def build_chains(llm: HuggingFacePipeline):
    """
    명령어 파싱 및 변환을 위한 체인을 구축한다.

    :param llm: 로컬 LLM 파이프라인
    :return: JSON 및 Pydantic 체인
    """
    json_parser = JsonOutputParser()
    pyd_parser = PydanticOutputParser(pydantic_object=TotemPlan)
    json_format = json_parser.get_format_instructions()
    pyd_format = pyd_parser.get_format_instructions()
    chain_json = PROMPT.partial(format_instructions=json_format) | llm | json_parser
    chain_pyd = PROMPT.partial(format_instructions=pyd_format) | llm | pyd_parser
    return chain_json, chain_pyd


def parse_instruction(text: str, llm: HuggingFacePipeline) -> Dict[str, Any]:
    """
    주어진 텍스트 명령어를 파싱하여 명령 계획을 생성한다.

    :param text: 원본 텍스트
    :param llm: 로컬 LLM 파이프라인
    :return: 생성된 명령 계획
    """
    chain_json, chain_pyd = build_chains(llm)
    try:
        obj: TotemPlan = chain_pyd.invoke({"text": text})
        return normalize_and_add_speech(obj.model_dump(), text)
    except Exception:
        pass
    try:
        raw_dict = chain_json.invoke({"text": text})
        return normalize_and_add_speech(raw_dict, text)
    except Exception:
        raw_text = (
            PROMPT.partial(
                format_instructions=JsonOutputParser().get_format_instructions()
            )
            | llm
        ).invoke({"text": text})
        j = extract_last_json(raw_text) or extract_last_json(str(raw_text))
        if not j:
            print("\n==== RAW MODEL OUTPUT ====\n", raw_text)
            raise
        return normalize_and_add_speech(j, text)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Totem JSON parser with LangChain")
    parser.add_argument(
        "--text",
        type=str,
        default="move two tiles to the right then pick up the rock and go right about three tiles",
    )
    args = parser.parse_args()

    llm = build_local_llm()
    plan = parse_instruction(args.text, llm)
    print(json.dumps(plan, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
