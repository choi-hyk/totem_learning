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

import random

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
DTYPE = torch.float16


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
You are a parser for a totem game. Your task is to interpret a user's instruction and convert it into a single JSON object. The instruction may contain multiple commands linked by words like "and," "then," or by simple sequencing.

Only output a single JSON object with no extra text, no code fences, and no comments.
If the instruction cannot be mapped, produce the closest valid JSON that conforms to the schema.

Your JSON must follow this schema:
    - commands: an array of objects. Each object represents a single action.
    - type: one of [move, jump, turn, wait, pick].
    - dir: one of [NE, NW, SE, SW, E, W, N, S, F, B, L, R, NONE].
    - steps: an integer in [1, 20].
    - speed: one of [slow, normal, fast].
    - meta: an object with the key "source_text" containing the original instruction.

Never use code fences like ```json or ```.
Return only a single JSON object with no preface or instructions.
Return only the JSON, nothing else.


Instruction: {text}
""".strip()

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


# 토템의 명령 목록을 기반으로 로봇 언어를 생성
def generate_robot_speech(commands: List[Dict[str, Any]]) -> str:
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

    random.shuffle(speech_parts)

    return "".join(speech_parts)


# 모델 산출물의 dir 동의어를 표준값으로 치환하고 기본값 보강, 그리고 로봇 언어 추가
def normalize_and_add_speech(plan: Dict[str, Any], source_text: str) -> Dict[str, Any]:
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


# 문자열 끝에서부터 균형 잡힌 { ... } JSON 객체 하나를 추출
# 코드펜스가 있으면 벗겨내고 처리
def extract_last_json(text: str):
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


def build_llm() -> HuggingFacePipeline:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        device_map="auto",
        torch_dtype=DTYPE,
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
    json_parser = JsonOutputParser()
    pyd_parser = PydanticOutputParser(pydantic_object=TotemPlan)

    json_format = json_parser.get_format_instructions()
    pyd_format = pyd_parser.get_format_instructions()

    chain_json = PROMPT.partial(format_instructions=json_format) | llm | json_parser
    chain_pyd = PROMPT.partial(format_instructions=pyd_format) | llm | pyd_parser
    return chain_json, chain_pyd


def parse_instruction(text: str, llm: HuggingFacePipeline) -> Dict[str, Any]:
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

    llm = build_llm()
    plan = parse_instruction(args.text, llm)
    print(json.dumps(plan, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
