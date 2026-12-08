"""SciGym-small の各問題で、反応を除いたモデル（partial.xml）を LLM に 1 回だけ見せ、欠けている反応を答えさせ、公式の評価器で STE を測る。

各工程の関数は、前の工程のファイルを読み、自分の結果をファイルに書く。設定値は、引数で受ける。
どの関数がどのファイルを読み書きしたかは、実験の外（OS の観測）で記録される。
"""
import json
import os
import re
import statistics
import urllib.error
import urllib.request
from pathlib import Path
from typing import Annotated

from pydantic import Field, validate_call
from scigym.data import SBML
from scigym.data.question import Question
from scigym.eval import Evaluator


@validate_call(validate_return=True)
def read_partial_model(instance: Annotated[str, Field(min_length=1)], input_folder: str, file_name: str) -> str:
    return Path(input_folder, instance, file_name).read_text(encoding="utf-8")


@validate_call(validate_return=True)
def create_prompt(instance: Annotated[str, Field(min_length=1)], input_folder: str, file_name: str, template: str, placeholder: str,
                  prompt_folder: str) -> str:
    prompt = template.replace(placeholder, read_partial_model(instance, input_folder, file_name))
    Path(prompt_folder, f"{instance}.txt").write_text(prompt, encoding="utf-8")
    return prompt


@validate_call(validate_return=True)
def ask_model(instance: Annotated[str, Field(min_length=1)], prompt_folder: str, response_folder: str, endpoint_path: str, model: str,
              max_tokens: int, temperature: float, top_k: int, top_p: float, min_p: float, repeat_penalty: float, seed: int,
              timeout_seconds: int) -> tuple[str, str | None]:
    """プロンプトのファイルを、LLM の API に 1 回だけ送る。失敗したら、レスポンスは空にし、例外の値を返す（やり直さない）。"""
    prompt = Path(prompt_folder, f"{instance}.txt").read_text(encoding="utf-8")
    body = json.dumps({"model": model, "max_tokens": max_tokens, "temperature": temperature, "top_k": top_k, "top_p": top_p, "min_p": min_p,
                       "repeat_penalty": repeat_penalty, "seed": seed, "messages": [{"role": "user", "content": prompt}]})
    request = urllib.request.Request(os.environ["LLM_BASE_URL"] + endpoint_path, data=body.encode(), headers={"Content-Type": "application/json"},
                                     method="POST")
    answer, failure = "", None
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            answer = json.loads(response.read())["choices"][0]["message"]["content"] or ""
    except (urllib.error.URLError, OSError, KeyError, IndexError, TypeError, ValueError) as error:
        failure = repr(error)
    Path(response_folder, f"{instance}.txt").write_text(answer, encoding="utf-8")
    return answer, failure


@validate_call(validate_return=True)
def extract_model(instance: Annotated[str, Field(min_length=1)], input_folder: str, file_name: str, response_folder: str, submission_folder: str,
                  block_pattern: str, element_pattern: str, reactions_pattern: str) -> str:
    """レスポンスの最後の xml のコードブロックから、<listOfReactions> の要素（属性があってもよい）を取り出し、partial.xml に入れたモデルを書く。取り出せなければ、空を書く。"""
    response = Path(response_folder, f"{instance}.txt").read_text(encoding="utf-8")
    blocks = re.findall(block_pattern, response)
    element = re.search(element_pattern, blocks[-1]) if blocks else None
    partial_model = read_partial_model(instance, input_folder, file_name)
    if element is None:
        submitted = ""
    elif "</listOfReactions>" in partial_model:  # 反応が残っているモデルには、要素の中身を、残っている反応の後ろに足す
        reactions = re.search(reactions_pattern, element.group(1)).group(1)
        submitted = partial_model.replace("</listOfReactions>", reactions + "</listOfReactions>", 1)
    else:
        submitted = partial_model.replace("</model>", element.group(1) + "\n</model>", 1)
    Path(submission_folder, f"{instance}.xml").write_text(submitted, encoding="utf-8")
    return submitted


@validate_call(validate_return=True)
def evaluate_model(instance: Annotated[str, Field(min_length=1)], answer_folder: str, submission_folder: str, score_folder: str,
                   task_difficulty: str, invalid_submission_error: float) -> tuple[float, str | None]:
    """SciGym 公式の評価器で、提出したモデルの STE を測る。提出が無効（読めない、シミュレーションできない）なら、STE は invalid_submission_error にし、例外の値を返す。"""
    question = Question(sbml_directory_path=str(Path(answer_folder, instance)), task_difficulty=task_difficulty)
    evaluator = Evaluator(true_sbml=question.get_original_sbml(), incomplete_sbml=question.get_partial_sbml(),
                          incomplete_runnable_sbml=question.get_runnable_partial_sbml())
    submitted = Path(submission_folder, f"{instance}.xml").read_text(encoding="utf-8")
    error, failure = invalid_submission_error, None
    try:
        measured = float(evaluator(pred_sbml=SBML(submitted)).to_dict()["observe_smape"])
        # 数でない値（NaN）は、どの比較も成り立たないので、こちらに入らない
        if 0 <= measured <= 1:
            error = measured
        else:
            failure = f"simulationTrajectoryError is not in [0, 1]: {measured!r}"
    except Exception as exception:
        failure = repr(exception)
    Path(score_folder, f"{instance}.json").write_text(json.dumps({"instance": instance, "simulationTrajectoryError": error,
                                                                   "submissionEvaluated": failure is None}), encoding="utf-8")
    return error, failure


@validate_call(validate_return=True)
def mean_error(instances: Annotated[list[str], Field(min_length=1)], score_folder: str, output_file: str,
               key: str) -> Annotated[float, Field(ge=0, le=1)]:
    """問題ごとの STE の、単純平均。"""
    errors = []
    for instance in instances:
        errors.append(json.loads(Path(score_folder, f"{instance}.json").read_text(encoding="utf-8"))[key])
    mean = statistics.fmean(errors)
    Path(output_file).write_text(json.dumps({"meanSimulationTrajectoryError": mean}), encoding="utf-8")
    return mean
